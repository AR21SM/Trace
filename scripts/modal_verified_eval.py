import hashlib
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


def _synced_reference_clip(video, audio, seed, video_size=75, audio_size=48000):
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    start_v = 0
    if video.shape[0] > video_size:
        max_v = video.shape[0] - video_size
        start_v = rng.randint(0, max_v)
        video = video[start_v:start_v + video_size]
    elif video.shape[0] < video_size:
        need = video_size - video.shape[0]
        if video.shape[0] == 0:
            raise ValueError("Reference video has zero frames.")
        x = video.permute(1, 2, 3, 0)
        x = F.pad(x, (0, need), "replicate")
        video = x.permute(3, 0, 1, 2)

    if audio.shape[0] > audio_size:
        max_a = audio.shape[0] - audio_size
        start_a = min(max_a, max(0, int(round(start_v * (16000.0 / 25.0)))))
        audio = audio[start_a:start_a + audio_size]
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
    model = Referee(cfg, ckpt_path=str(CHECKPOINT))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cpu":
        model = model.float()
    model.eval()
    return model, cfg, device


def _encode_clip_features(model, device, transform, path: str, ref_seed: int, need_target=True, need_ref=True):
    import torch

    v, a = _load_pair(path)
    transformer = model.backbone.transformer
    out = {}

    if need_target:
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

        target_v_batch = torch.stack(tvs).to(device).float()
        target_a_batch = torch.stack(tas).to(device).float()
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
        out["orig_tgt"] = orig_tgt
        out["id_tgt"] = id_tgt
        out["num_windows"] = int(n)

    if need_ref:
        rv_clip, ra_clip = _synced_reference_clip(v, a, seed=ref_seed)
        ref = transform({"video": rv_clip, "audio": ra_clip, "meta": {"video": {}, "audio": {}}})
        ref_v_batch = ref["video"].unsqueeze(0).to(device).float()
        ref_a_batch = ref["audio"].unsqueeze(0).to(device).float()
        with torch.no_grad():
            ref_v, ref_a = model._process_input(ref_v_batch, ref_a_batch)
            off_r = transformer.OFF_tok.expand(1, -1, -1)
            mod_r = transformer.MOD_tok.expand(1, -1, -1)
            orig_ref = torch.cat((off_r, ref_v, mod_r, ref_a), dim=1)
            if hasattr(transformer, "pos_emb_cfg"):
                orig_ref = transformer.pos_emb_cfg(orig_ref)
            orig_ref = orig_ref[:, 1:, :]
            id_ref = model.id_bottleneck(orig_ref)
        out["id_ref"] = id_ref

    return out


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

    rf_margins = (logits_rf[:, 1] - logits_rf[:, 0]).detach().cpu()
    id_margins = (logits_id[:, 1] - logits_id[:, 0]).detach().cpu()

    return {
        "real_prob": float(rf_probs[0].detach().cpu()),
        "fake_prob": float(rf_probs[1].detach().cpu()),
        "prediction": int(torch.argmax(rf_probs).detach().cpu()),
        "different_id_prob": float(id_probs[0].detach().cpu()),
        "same_id_prob": float(id_probs[1].detach().cpu()),
        "rf_logit_margin": float(rf_margins.mean()),
        "id_logit_margin": float(id_margins.mean()),
        "num_target_windows": int(n),
    }


def _clip_seed(ident: str, rank: int) -> int:
    h = int(hashlib.md5(f"{ident}_R{rank}".encode()).hexdigest()[:8], 16)
    return 1337 + (h % 100000)


@app.function(
    image=referee_image,
    cpu=8,
    memory=16384,
    volumes={"/vol": volume},
    timeout=30 * 60,
    max_containers=50,
)
def eval_speaker_chunk(speaker_specs: list):
    import torch
    torch.set_num_threads(8)
    model, cfg, device = _prepare_model()
    transform = _build_transform(cfg)

    single_rows = []
    gal_tr_rows = []
    w2l_pair_rows = []
    sham_pair_rows = []
    hifi_pair_rows = []

    t0 = time.time()
    for spec in speaker_specs:
        ident = spec["identity"]
        targets = spec["targets"]
        refs = spec["refs"]

        tgt_cache = {}
        for t in targets:
            tgt_cache[t["target_sample_id"]] = _encode_clip_features(
                model, device, transform, t["path"], ref_seed=1337, need_target=True, need_ref=False
            )

        ref_cache = {}
        for r in refs:
            rank = r["rank"]
            seed = _clip_seed(ident, rank)
            ref_cache[f"R{rank}_clean"] = _encode_clip_features(
                model, device, transform, r["clean"], ref_seed=seed, need_target=True, need_ref=True
            )
            ref_cache[f"R{rank}_w2l"] = _encode_clip_features(
                model, device, transform, r["w2l"], ref_seed=seed, need_target=True, need_ref=True
            )
            ref_cache[f"R{rank}_sham"] = _encode_clip_features(
                model, device, transform, r["sham"], ref_seed=seed, need_target=True, need_ref=(rank == 1)
            )
            ref_cache[f"R{rank}_hifi"] = _encode_clip_features(
                model, device, transform, r["hifi"], ref_seed=seed, need_target=True, need_ref=True
            )
            if rank == 1:
                ref_cache["R1_asham"] = _encode_clip_features(
                    model, device, transform, r["asham"], ref_seed=seed, need_target=False, need_ref=True
                )

        for t in targets:
            sid = t["target_sample_id"]
            base = {
                "identity": ident,
                "target_sample_id": sid,
                "target_type": t["target_type"],
                "fake_label": t["fake_label"],
                "target_category": t["target_category"],
                "modify_type": t["modify_type"],
                "referee_split": t["referee_split"],
            }
            for cond, rkey in [
                ("clean", "R1_clean"),
                ("video_sham", "R1_sham"),
                ("wav2lip", "R1_w2l"),
                ("audio_sham", "R1_asham"),
                ("hifigan", "R1_hifi"),
            ]:
                pred = _score_from_cached(model, tgt_cache[sid], ref_cache[rkey])
                single_rows.append({**base, "condition": cond, "ref_name": rkey, **pred})

            for rank in range(1, 6):
                for rtype, rkey in [("clean", f"R{rank}_clean"), ("wav2lip", f"R{rank}_w2l")]:
                    pred = _score_from_cached(model, tgt_cache[sid], ref_cache[rkey])
                    gal_tr_rows.append({**base, "ref_rank": rank, "ref_type": rtype, "ref_name": rkey, **pred})

        w2l_clips = []
        hifi_clips = []
        for rank in range(1, 6):
            w2l_clips.append((rank, "clean", f"R{rank}_clean"))
            w2l_clips.append((rank, "wav2lip", f"R{rank}_w2l"))
            hifi_clips.append((rank, "clean", f"R{rank}_clean"))
            hifi_clips.append((rank, "hifigan", f"R{rank}_hifi"))

        for r1, t1, n1 in w2l_clips:
            for r2, t2, n2 in w2l_clips:
                if r1 == r2:
                    continue
                pred = _score_from_cached(model, ref_cache[n1], ref_cache[n2])
                w2l_pair_rows.append({
                    "identity": ident,
                    "clip1_name": n1, "clip1_type": t1, "clip1_rank": r1,
                    "clip2_name": n2, "clip2_type": t2, "clip2_rank": r2,
                    **pred,
                })

        for r1 in range(1, 6):
            n1 = f"R{r1}_sham"
            for r2 in range(1, 6):
                if r1 == r2:
                    continue
                n2 = f"R{r2}_clean"
                pred = _score_from_cached(model, ref_cache[n1], ref_cache[n2])
                sham_pair_rows.append({
                    "identity": ident,
                    "clip1_name": n1, "clip1_type": "video_sham", "clip1_rank": r1,
                    "clip2_name": n2, "clip2_type": "clean", "clip2_rank": r2,
                    **pred,
                })

        for r1, t1, n1 in hifi_clips:
            for r2, t2, n2 in hifi_clips:
                if r1 == r2:
                    continue
                pred = _score_from_cached(model, ref_cache[n1], ref_cache[n2])
                hifi_pair_rows.append({
                    "identity": ident,
                    "clip1_name": n1, "clip1_type": t1, "clip1_rank": r1,
                    "clip2_name": n2, "clip2_type": t2, "clip2_rank": r2,
                    **pred,
                })

        print(f"[{ident}] done in {time.time()-t0:.1f}s", flush=True)

    return {
        "single": single_rows,
        "gal_tr": gal_tr_rows,
        "w2l_pairs": w2l_pair_rows,
        "sham_pairs": sham_pair_rows,
        "hifi_pairs": hifi_pair_rows,
    }


@app.local_entrypoint()
def main():
    import pandas as pd

    df_t = pd.read_csv("results/v2_verified_targets_manifest.csv")
    df_g = pd.read_csv("phase2c_100_k5_galleries.csv")
    unique_ids = sorted(df_g["identity"].unique().tolist())

    specs = []
    for ident in unique_ids:
        tsub = df_t[df_t["identity"] == ident]
        targets = [
            {
                "target_sample_id": r.target_sample_id,
                "target_type": r.target_type,
                "fake_label": int(r.fake_label),
                "target_category": r.target_category,
                "modify_type": r.modify_type,
                "referee_split": r.referee_split,
                "path": f"/vol/verified_targets_v2/{r.local_file}",
            }
            for r in tsub.itertuples()
        ]
        gsub = df_g[df_g["identity"] == ident].sort_values(by="ref_rank")
        refs = []
        for rank, fn in enumerate(gsub["ref_filename"].tolist(), 1):
            refs.append({
                "rank": rank,
                "clean": f"/vol/phase2c_data/references_clean/{fn}",
                "w2l": f"/vol/phase2c_data/references_wav2lip/{fn.replace('.mp4', '_w2l.mp4')}",
                "sham": f"/vol/phase2c_data/references_sham/{fn.replace('.mp4', '_sham.mp4')}",
                "hifi": f"/vol/phase3a_data/references_hifigan/{fn}",
                "asham": f"/vol/phase3a_data/references_audio_sham/{fn}",
            })
        specs.append({"identity": ident, "targets": targets, "refs": refs})

    chunks = [specs[i:i + 2] for i in range(0, len(specs), 2)]
    print(f"Dispatching {len(specs)} speakers across {len(chunks)} cached CPU containers...")

    all_single, all_gal, all_w2l, all_sham, all_hifi = [], [], [], [], []
    for res in eval_speaker_chunk.map(chunks):
        all_single.extend(res["single"])
        all_gal.extend(res["gal_tr"])
        all_w2l.extend(res["w2l_pairs"])
        all_sham.extend(res["sham_pairs"])
        all_hifi.extend(res["hifi_pairs"])

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(all_single).to_csv("results/v2_single_ref_audit.csv", index=False)
    pd.DataFrame(all_gal).to_csv("results/v2_gallery_target_ref.csv", index=False)
    pd.DataFrame(all_w2l).to_csv("results/v2_directed_pairs_w2l.csv", index=False)
    pd.DataFrame(all_sham).to_csv("results/v2_directed_pairs_sham.csv", index=False)
    pd.DataFrame(all_hifi).to_csv("results/v2_directed_pairs_hifi.csv", index=False)
    print(
        f"Saved v2 CSVs: single={len(all_single)}, gal_tr={len(all_gal)}, "
        f"w2l_pairs={len(all_w2l)}, sham_pairs={len(all_sham)}, hifi_pairs={len(all_hifi)}"
    )
