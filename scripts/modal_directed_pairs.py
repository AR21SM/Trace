import json
import random
import sys
import time
from pathlib import Path

import modal

APP_NAME = "referee-reference-contamination"
VOLUME_NAME = "referee-research"
REFEREE_REPO = "https://github.com/ewha-mmai/referee.git"
REFEREE_COMMIT = "fed10f8697ed2c14ceb0530b6da9bfed928330b4"
WAV2LIP_REPO = "https://github.com/Rudrabha/Wav2Lip.git"
HIFIGAN_REPO = "https://github.com/jik876/hifi-gan.git"
POI_REPO = "https://github.com/grip-unina/poi-forensics.git"

CHECKPOINT = Path("/vol/checkpoints/pretrained.pth")
VOL = Path("/vol")
MANIFEST_DIR = VOL / "manifests"
RESULTS_DIR = VOL / "results"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

referee_image = (
    modal.Image.micromamba(python_version="3.10")
    .micromamba_install("git", "ffmpeg", "curl", "av=12.3.0", channels=["conda-forge"])
    .run_commands(
        f"git clone {REFEREE_REPO} /opt/referee",
        f"cd /opt/referee && git checkout {REFEREE_COMMIT}",
        f"git clone {WAV2LIP_REPO} /opt/wav2lip",
        f"git clone {HIFIGAN_REPO} /opt/hifi-gan",
        f"git clone {POI_REPO} /opt/poi-forensics || true",
        "sed -i 's/librosa.filters.mel(hp.sample_rate, hp.n_fft/librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft/g' /opt/wav2lip/audio.py",
        "python -c \"f = open('/opt/wav2lip/inference.py'); s = f.read(); f.close(); s = s.replace('if rect is None:\\n\\t\\t\\tcv2.imwrite(\\x27temp/faulty_frame.jpg\\x27, image) # check this frame where the face was not detected.\\n\\t\\t\\traise ValueError(\\x27Face not detected! Ensure the video contains a face in all the frames.\\x27)', 'if rect is None:\\n\\t\\t\\trect = [0, 0, image.shape[1], image.shape[0]]'); open('/opt/wav2lip/inference.py', 'w').write(s)\"",
        "mkdir -p /opt/wav2lip/face_detection/detection/sfd",
        "python -m pip install --upgrade pip setuptools wheel",
        "python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --extra-index-url https://download.pytorch.org/whl/cu118",
        "python -m pip install 'setuptools<70' braceexpand einops fsspec ftfy fvcore huggingface_hub matplotlib numpy==1.23.5 omegaconf pandas Pillow regex requests scikit-learn timm==0.6.12 tqdm transformers==4.27.4 wandb webdataset librosa==0.10.2 opencv-python soundfile scipy hyperpyyaml sentencepiece facenet-pytorch gdown yacs pydub scikit-image segmentation-models-pytorch efficientnet-pytorch albumentations scikit-video",
        "python -m pip install --no-deps speechbrain",
    )
)

app = modal.App(APP_NAME)


def _load_pair(path: str):
    sys.path.insert(0, "/opt/referee")
    from dataset.dataset_utils import get_video_and_audio
    video, audio, _ = get_video_and_audio(path, get_meta=True)
    return video, audio


def _pad_target_video(v, size):
    import torch.nn.functional as F
    if v.shape[0] >= size:
        return v
    need = size - v.shape[0]
    x = v.permute(1, 2, 3, 0)
    x = F.pad(x, (0, need), "constant", 0)
    return x.permute(3, 0, 1, 2)


def _pad_target_audio(a, size):
    import torch.nn.functional as F
    if a.shape[0] >= size:
        return a
    return F.pad(a, (0, size - a.shape[0]), "constant", 0)


def _fixed_reference_clip(video, audio, seed, video_size=75, audio_size=48000):
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)

    if video.shape[0] > video_size:
        start = rng.randint(0, video.shape[0] - video_size)
        video = video[start:start + video_size]
    elif video.shape[0] < video_size:
        need = video_size - video.shape[0]
        if video.shape[0] == 0:
            raise ValueError("Reference video has zero frames.")
        x = video.permute(1, 2, 3, 0)
        x = F.pad(x, (0, need), "replicate")
        video = x.permute(3, 0, 1, 2)

    if audio.shape[0] > audio_size:
        start = rng.randint(0, audio.shape[0] - audio_size)
        audio = audio[start:start + audio_size]
    elif audio.shape[0] < audio_size:
        need = audio_size - audio.shape[0]
        if audio.shape[0] == 0:
            audio = torch.zeros(audio_size, dtype=torch.float32)
        else:
            audio = F.pad(audio, (0, need), "replicate")

    return video, audio


def _build_transform(cfg):
    sys.path.insert(0, "/opt/referee")
    from torchvision import transforms as T
    from utils.utils import instantiate_from_config
    transforms = [instantiate_from_config(tc) for tc in cfg.transform_sequence_test]
    return T.Compose(transforms)


def _prepare_model():
    sys.path.insert(0, "/opt/referee")
    import torch
    from omegaconf import OmegaConf
    from model.referee import Referee

    cfg = OmegaConf.load("/opt/referee/configs/pair_sync.yaml")
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing {CHECKPOINT}.")

    model = Referee(cfg, ckpt_path=str(CHECKPOINT))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cpu":
        model = model.float()
    model.eval()
    return model, cfg, device


def _encode_clip_features(model, device, transform, path: str, ref_seed: int):
    import torch

    v, a = _load_pair(path)

    clip_seconds = 2.88
    fps = 25
    audio_sr = 16000
    stride_seconds = clip_seconds * 0.95

    vwin = int(clip_seconds * fps)
    vstride = int(stride_seconds * fps)
    awin = int(clip_seconds * audio_sr)
    astride = int(stride_seconds * audio_sr)

    tv_pad = _pad_target_video(v, vwin)
    ta_pad = _pad_target_audio(a, awin)

    v_windows = tv_pad.unfold(0, vwin, vstride).permute(0, 4, 1, 2, 3)
    a_windows = ta_pad.unfold(0, awin, astride)
    n = min(v_windows.shape[0], a_windows.shape[0])
    v_windows = v_windows[:n]
    a_windows = a_windows[:n]

    tvs, tas = [], []
    for k in range(n):
        tgt = transform({"video": v_windows[k], "audio": a_windows[k], "meta": {"video": {}, "audio": {}}})
        tvs.append(tgt["video"])
        tas.append(tgt["audio"])

    rv_clip, ra_clip = _fixed_reference_clip(v, a, seed=ref_seed)
    ref = transform({"video": rv_clip, "audio": ra_clip, "meta": {"video": {}, "audio": {}}})

    target_v_batch = torch.stack(tvs).to(device).float()
    target_a_batch = torch.stack(tas).to(device).float()
    ref_v_batch = ref["video"].unsqueeze(0).to(device).float()
    ref_a_batch = ref["audio"].unsqueeze(0).to(device).float()

    transformer = model.backbone.transformer

    with torch.no_grad():
        tgt_v, tgt_a = model._process_input(target_v_batch, target_a_batch)
        B_t = tgt_v.size(0)
        off_t = transformer.OFF_tok.expand(B_t, -1, -1)
        mod_t = transformer.MOD_tok.expand(B_t, -1, -1)
        orig_tgt = torch.cat((off_t, tgt_v, mod_t, tgt_a), dim=1)
        if hasattr(transformer, "pos_emb_cfg"):
            orig_tgt = transformer.pos_emb_cfg(orig_tgt)
        orig_tgt = orig_tgt[:, 1:, :]
        id_tgt = model.id_bottleneck(orig_tgt)

        ref_v, ref_a = model._process_input(ref_v_batch, ref_a_batch)
        off_r = transformer.OFF_tok.expand(1, -1, -1)
        mod_r = transformer.MOD_tok.expand(1, -1, -1)
        orig_ref = torch.cat((off_r, ref_v, mod_r, ref_a), dim=1)
        if hasattr(transformer, "pos_emb_cfg"):
            orig_ref = transformer.pos_emb_cfg(orig_ref)
        orig_ref = orig_ref[:, 1:, :]
        id_ref = model.id_bottleneck(orig_ref)

    return {
        "orig_tgt": orig_tgt,
        "id_tgt": id_tgt,
        "id_ref": id_ref,
        "num_windows": int(n),
    }


def _score_from_cached(model, tgt_cache, ref_cache):
    import torch

    orig_tgt = tgt_cache["orig_tgt"]
    id_tgt = tgt_cache["id_tgt"]
    n = tgt_cache["num_windows"]
    id_ref = ref_cache["id_ref"].expand(n, -1, -1)
    transformer = model.backbone.transformer

    with torch.no_grad():
        for block in model.cross_attention_blocks:
            tgt_id_query = block(query=id_tgt, key_value=id_ref)
        id_feat = tgt_id_query.mean(dim=1)

        cls_tok = model.cls_tok.expand(n, -1, -1)
        cls_label = torch.zeros(n, 1, dtype=torch.long, device=cls_tok.device)
        cls_tok = cls_tok + model.seg_emb(cls_label)
        id_label = torch.ones(n, tgt_id_query.size(1), dtype=torch.long, device=tgt_id_query.device)
        tgt_id_query = tgt_id_query + model.seg_emb(id_label)

        x_tgt = torch.cat((cls_tok, tgt_id_query, orig_tgt), dim=1)
        x = transformer.drop(x_tgt)
        x = transformer.blocks(x)
        x = transformer.ln_f(x)

        cls_token = x[:, 0, :]
        logits_rf = model.cls_head_rf(cls_token)
        logits_id = model.cls_head_id(id_feat)

    rf_probs = torch.softmax(logits_rf, dim=1).mean(dim=0)
    id_probs = torch.softmax(logits_id, dim=1).mean(dim=0)

    rf_real_logits = logits_rf[:, 0].detach().cpu()
    rf_fake_logits = logits_rf[:, 1].detach().cpu()
    rf_margins = rf_fake_logits - rf_real_logits

    id_diff_logits = logits_id[:, 0].detach().cpu()
    id_same_logits = logits_id[:, 1].detach().cpu()
    id_margins = id_same_logits - id_diff_logits

    return {
        "real_prob": float(rf_probs[0].detach().cpu()),
        "fake_prob": float(rf_probs[1].detach().cpu()),
        "prediction": int(torch.argmax(rf_probs).detach().cpu()),
        "different_id_prob": float(id_probs[0].detach().cpu()),
        "same_id_prob": float(id_probs[1].detach().cpu()),
        "rf_real_logit_mean": float(rf_real_logits.mean()),
        "rf_fake_logit_mean": float(rf_fake_logits.mean()),
        "rf_logit_margin": float(rf_margins.mean()),
        "rf_logit_margin_std": float(rf_margins.std()) if n > 1 else 0.0,
        "id_diff_logit_mean": float(id_diff_logits.mean()),
        "id_same_logit_mean": float(id_same_logits.mean()),
        "id_logit_margin": float(id_margins.mean()),
        "id_logit_margin_std": float(id_margins.std()) if n > 1 else 0.0,
        "num_target_windows": int(n),
    }


@app.function(
    image=referee_image,
    cpu=8,
    memory=16384,
    volumes={"/vol": volume},
    timeout=30 * 60,
    max_containers=50,
)
def eval_identities_directed_chunk(identity_specs: list, base_seed: int = 1337):
    import torch
    torch.set_num_threads(8)
    model, cfg, device = _prepare_model()
    transform = _build_transform(cfg)

    rows = []
    t0 = time.time()
    for spec in identity_specs:
        ident = spec["identity"]
        clips = spec["clips"]
        feat_cache = {}
        for c_idx, c in enumerate(clips):
            feat_cache[c["name"]] = _encode_clip_features(
                model, device, transform, c["path"], ref_seed=base_seed + c_idx
            )

        for c1 in clips:
            for c2 in clips:
                if c1["rank"] == c2["rank"]:
                    continue
                pred = _score_from_cached(model, feat_cache[c1["name"]], feat_cache[c2["name"]])
                rows.append({
                    "identity": ident,
                    "pair_id": f"{ident}_{c1['name']}_vs_{c2['name']}",
                    "clip1_name": c1["name"],
                    "clip1_type": c1["type"],
                    "clip1_rank": c1["rank"],
                    "clip1_path": c1["path"],
                    "clip2_name": c2["name"],
                    "clip2_type": c2["type"],
                    "clip2_rank": c2["rank"],
                    "clip2_path": c2["path"],
                    **pred,
                })
        print(f"[{ident}] 80 directed pairs done in {time.time()-t0:.1f}s", flush=True)
    return rows


@app.function(
    image=referee_image,
    cpu=4,
    memory=8192,
    volumes={"/vol": volume},
    timeout=30 * 60,
)
def run_all_directed_wav2lip_pairs():
    import pandas as pd

    volume.reload()
    df_gal = pd.read_csv(VOL / "phase2c_100_k5_galleries.csv")
    unique_ids = sorted(df_gal["identity"].unique().tolist())

    specs = []
    for ident in unique_ids:
        sub = df_gal[df_gal["identity"] == ident].sort_values(by="ref_rank")
        clips = []
        for rank, fn in enumerate(sub["ref_filename"].tolist(), 1):
            clean_p = f"/vol/phase2c_data/references_clean/{fn}"
            w2l_p = f"/vol/phase2c_data/references_wav2lip/{fn.replace('.mp4', '_w2l.mp4')}"
            clips.append({"rank": rank, "type": "clean", "name": f"R{rank}_clean", "path": clean_p})
            clips.append({"rank": rank, "type": "wav2lip", "name": f"R{rank}_w2l", "path": w2l_p})
        specs.append({"identity": ident, "clips": clips})

    chunks = [specs[i:i + 2] for i in range(0, len(specs), 2)]
    print(f"Dispatching {len(specs)} identities (8,000 directed pairs) across {len(chunks)} cached CPU containers...")

    all_rows = []
    for res in eval_identities_directed_chunk.map(chunks):
        all_rows.extend(res)

    df_out = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "phase2c_pairwise_directed_full.csv"
    df_out.to_csv(out_path, index=False)
    volume.commit()
    print(f"Saved {len(df_out)} full directed pairs to {out_path}")
    return {"status": "success", "rows": len(df_out)}
