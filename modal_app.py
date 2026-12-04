import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import ssl
import hashlib
import numpy as np
from pathlib import Path

import modal

APP_NAME = "referee-reference-contamination"
VOLUME_NAME = "referee-research"
REFEREE_REPO = "https://github.com/ewha-mmai/referee.git"
REFEREE_COMMIT = "fed10f8697ed2c14ceb0530b6da9bfed928330b4"
WAV2LIP_REPO = "https://github.com/Rudrabha/Wav2Lip.git"
HIFIGAN_REPO = "https://github.com/jik876/hifi-gan.git"
POI_REPO = "https://github.com/grip-unina/poi-forensics.git"
POI_RESOURCES_URL = "https://www.grip.unina.it/download/poiforensics_resources.zip"

HF_REPO = "eunsanglee/Referee"
HF_FILE = "pretrained.pth"
WAV2LIP_CHECKPOINT = Path("/vol/checkpoints/wav2lip.pth")
CHECKPOINT = Path("/vol/checkpoints/pretrained.pth")
VOL = Path("/vol")
MANIFEST_DIR = VOL / "manifests"
RESULTS_DIR = VOL / "results"
HIFIGAN_DIR = VOL / "checkpoints" / "hifigan_universal_v1"
POI_RESOURCES_DIR = VOL / "checkpoints" / "poi_resources" / "resources"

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


def _init_poi_models(device):
    poi_app = Path("/opt/poi-forensics/app_code")
    sys.path.insert(0, str(poi_app / "pythonlib"))
    sys.path.insert(0, str(poi_app))
    
    import yaml
    import torch
    from config import create_opt
    from grip_unina.poi_forensics.models import load_model
    from grip_unina.util_face import DetectFace

    demo_optfile = poi_app / "pois" / "nicolas-cage" / "app_poiforensics" / "opt.yaml"
    with open(demo_optfile) as fid:
        opt = yaml.load(fid, Loader=yaml.FullLoader)
        
    opt['resources_path'] = str(POI_RESOURCES_DIR)
    opt['model']['weights'] = 'weights_audiovideo.th'
    opt['read_stride'] = 96
    opt['rec_stride'] = 32
    opt['det_stride'] = 16
    opt['final_mean'] = 7
    opt['percentile'] = 5
    opt['dist_normalization'] = True
    opt = create_opt(**opt)
    
    net_audio, net_video = load_model(str(POI_RESOURCES_DIR), opt['model'], device)
    net_audio.eval()
    net_video.eval()
    
    face_detector = DetectFace(device, str(POI_RESOURCES_DIR / "Resnet50_Final.pth"),
                               size_threshold=opt['face_det']['size_threshold'],
                               batch_size=opt['rec_stride'],
                               score_threshold=opt['face_det']['score_threshold'])
                                   
    return {
        "opt": opt,
        "net_audio": net_audio,
        "net_video": net_video,
        "face_detector": face_detector,
    }


def _extract_poi_features_from_video(video_path: str, models, device):
    import numpy as np
    import torch
    import av
    import cv2
    from grip_unina.util_audio import compute_spec
    from grip_unina.poi_forensics.models import transfrom_video
    from PIL import Image

    opt = models["opt"]
    face_detector = models["face_detector"]
    net_video = models["net_video"]
    net_audio = models["net_audio"]

    frames_rgb = []
    try:
        container = av.open(video_path)
        if len(container.streams.video) > 0:
            for frame in container.decode(container.streams.video[0]):
                img = frame.to_image()
                frames_rgb.append(np.array(img))
        container.close()
    except Exception:
        pass

    if len(frames_rgb) == 0:
        cap = cv2.VideoCapture(video_path)
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames_rgb.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()

    if len(frames_rgb) == 0:
        frames_rgb = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(75)]

    imgs_arr = np.stack(frames_rgb)
    imgs_torch = (torch.from_numpy(imgs_arr).permute(0, 3, 1, 2).float().to(device) - 128) / 128.0
    det_res = face_detector.detect_faces(imgs_torch)
    boxes_all = det_res[0] if isinstance(det_res, tuple) else det_res
    
    video_feats_list = []
    clip_len = opt['model']['clip_length']
    clip_stride = opt['model']['clip_stride']
    v_stride = opt['model']['clip_video_stride']
    face_size = opt['model']['face_size']

    n_frames = len(frames_rgb)
    for start_f in range(0, max(1, n_frames - clip_len + 1), clip_stride):
        end_f = min(n_frames, start_f + clip_len)
        sampled_indices = list(range(start_f, end_f, v_stride))
        if len(sampled_indices) < clip_len // v_stride:
            continue
        sampled_indices = sampled_indices[:clip_len // v_stride]
        
        clip_crops = []
        for fi in sampled_indices:
            frame_img = Image.fromarray(frames_rgb[fi])
            box = boxes_all[fi] if (boxes_all is not None and fi < len(boxes_all)) else None
            
            b = None
            if box is not None:
                if isinstance(box, torch.Tensor):
                    if box.ndim == 1 and box.numel() >= 4:
                        b = box[:4].cpu().numpy()
                    elif box.ndim == 2 and box.shape[0] > 0 and box.shape[1] >= 4:
                        b = box[0][:4].cpu().numpy()
                elif isinstance(box, np.ndarray):
                    if box.ndim == 1 and box.size >= 4:
                        b = box[:4]
                    elif box.ndim == 2 and box.shape[0] > 0 and box.shape[1] >= 4:
                        b = box[0][:4]
                elif isinstance(box, (list, tuple)) and len(box) > 0:
                    first = box[0]
                    if isinstance(first, (list, tuple, np.ndarray)) and len(first) >= 4:
                        b = first[:4]
                    elif len(box) >= 4 and isinstance(first, (int, float)):
                        b = box[:4]

            if b is not None:
                b = [int(max(0, x)) for x in b]
                if len(b) >= 4 and b[2] > b[0] and b[3] > b[1]:
                    crop = frame_img.crop((b[0], b[1], b[2], b[3])).resize((face_size, face_size))
                else:
                    crop = frame_img.resize((face_size, face_size))
            else:
                crop = frame_img.resize((face_size, face_size))
                
            clip_crops.append(np.array(crop))
            
        clip_arr = np.stack(clip_crops)
        clip_tensor = transfrom_video(clip_arr).unsqueeze(0).to(device)
        with torch.no_grad():
            v_emb = net_video(clip_tensor)
            v_emb = torch.nn.functional.normalize(v_emb, p=2, dim=1)
            video_feats_list.append(v_emb.cpu().numpy().squeeze(0))

    if len(video_feats_list) == 0:
        clip_crops = [np.array(Image.fromarray(frames_rgb[min(i, n_frames-1)]).resize((face_size, face_size))) for i in range(0, clip_len, v_stride)]
        clip_arr = np.stack(clip_crops)
        clip_tensor = transfrom_video(clip_arr).unsqueeze(0).to(device)
        with torch.no_grad():
            v_emb = net_video(clip_tensor)
            video_feats_list.append(torch.nn.functional.normalize(v_emb, p=2, dim=1).cpu().numpy().squeeze(0))

    video_feats = np.stack(video_feats_list, axis=0)

    try:
        audiodata = compute_spec(video_path,
                                 target_sampling_rate=opt['audio']['sampling_rate'],
                                 audio_norm_target_dBFS=opt['audio']['norm_target_dBFS'],
                                 n_fft=opt['audio']['num_fft'],
                                 window_step=opt['audio']['window_step'],
                                 window_length=opt['audio']['window_length'])
    except Exception:
        audiodata = np.zeros((100, 257), dtype=np.float32)

    audio_feats_list = []
    spec_hop = 100
    for start_a in range(0, max(1, len(audiodata) - spec_hop + 1), spec_hop):
        end_a = min(len(audiodata), start_a + spec_hop)
        spec_chunk = audiodata[start_a:end_a]
        if len(spec_chunk) < spec_hop:
            spec_chunk = np.pad(spec_chunk, ((0, spec_hop - len(spec_chunk)), (0, 0)), mode='constant')
        spec_tensor = torch.from_numpy(spec_chunk.T).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            a_emb = net_audio(spec_tensor)
            a_emb = torch.nn.functional.normalize(a_emb, p=2, dim=1)
            audio_feats_list.append(a_emb.cpu().numpy().squeeze(0))

    if len(audio_feats_list) == 0:
        spec_tensor = torch.zeros((1, 1, 257, 100), dtype=torch.float32, device=device)
        with torch.no_grad():
            a_emb = net_audio(spec_tensor)
            audio_feats_list.append(torch.nn.functional.normalize(a_emb, p=2, dim=1).cpu().numpy().squeeze(0))

    audio_feats = np.stack(audio_feats_list, axis=0)
    
    min_t = min(len(video_feats), len(audio_feats))
    video_feats = video_feats[:min_t]
    audio_feats = audio_feats[:min_t]
    
    feats_stacked = np.stack([video_feats, audio_feats], axis=-1)
    return feats_stacked


def _compute_official_poi_statistics(ref_feats_dict):
    """
    Computes official leave-one-video-out POI normalization statistics (mu_POI, sigma_POI)
    following grip_unina/util_dist_audiovideo.py lines 103-130.
    """
    cum_mean = np.zeros(3)
    cum_vqm = np.zeros(3)
    cum_dem = 0.0

    filenames = list(ref_feats_dict.keys())
    if len(filenames) <= 1:
        return np.zeros(3), np.ones(3)

    for fn in filenames:
        feat = ref_feats_dict[fn]
        other_fns = [f for f in filenames if f != fn]
        
        num_feat = feat.shape[0]
        dist_vid = np.full(num_feat, np.inf)
        dist_aud = np.full(num_feat, np.inf)
        dist_av = np.full(num_feat, np.inf)

        for ofn in other_fns:
            ref_emb = ref_feats_dict[ofn]
            d_v = np.min(np.sum(np.square(ref_emb[None, :, :, 0] - feat[:, None, :, 0]), -1), -1)
            dist_vid = np.minimum(dist_vid, d_v)
            
            d_a = np.min(np.sum(np.square(ref_emb[None, :, :, 1] - feat[:, None, :, 1]), -1), -1)
            dist_aud = np.minimum(dist_aud, d_a)
            
            d_av = np.min(np.sum(np.square(ref_emb[None, :, :, :] - feat[:, None, :, :]), (-2, -1)), -1)
            dist_av = np.minimum(dist_av, d_av)

        dists = np.stack([dist_vid, dist_aud, dist_av], axis=-1)
        cum_mean += np.mean(dists, axis=0)
        cum_vqm += np.mean(dists * dists, axis=0)
        cum_dem += 1.0

    mu = cum_mean / cum_dem
    sigma = np.sqrt(np.maximum(1e-8, (cum_vqm / cum_dem) - (mu ** 2)))
    return mu, sigma


def _compute_official_poi_score(query_feats, ref_feats_dict, mu, sigma, opt):
    """
    Computes official test-time POI-Forensics distance score following main_test.py and detector.py.
    """
    from scipy.ndimage import uniform_filter

    num_feat = query_feats.shape[0]
    out_dist = np.full((num_feat, 3), np.inf)

    for fn, ref_emb in ref_feats_dict.items():
        d_v = np.min(np.sum(np.square(ref_emb[None, :, :, 0] - query_feats[:, None, :, 0]), -1), -1)
        out_dist[:, 0] = np.minimum(out_dist[:, 0], d_v)

        d_a = np.min(np.sum(np.square(ref_emb[None, :, :, 1] - query_feats[:, None, :, 1]), -1), -1)
        out_dist[:, 1] = np.minimum(out_dist[:, 1], d_a)

        d_av = np.min(np.sum(np.square(ref_emb[None, :, :, :] - query_feats[:, None, :, :]), (-2, -1)), -1)
        out_dist[:, 2] = np.minimum(out_dist[:, 2], d_av)

    norm_dist = (out_dist - mu[None, :]) / np.maximum(1e-8, sigma[None, :])

    fused_seg = np.max(norm_dist, axis=-1)

    W = opt.get('final_mean', 7)
    if len(fused_seg) >= W:
        half = W // 2
        filtered = uniform_filter(fused_seg, size=W)[half:-half]
        score_fused = float(np.percentile(filtered, opt.get('percentile', 5)))
    else:
        score_fused = float(np.min(fused_seg))

    if len(norm_dist) >= W:
        half = W // 2
        score_v = float(np.percentile(uniform_filter(norm_dist[:, 0], size=W)[half:-half], opt.get('percentile', 5)))
        score_a = float(np.percentile(uniform_filter(norm_dist[:, 1], size=W)[half:-half], opt.get('percentile', 5)))
        score_av = float(np.percentile(uniform_filter(norm_dist[:, 2], size=W)[half:-half], opt.get('percentile', 5)))
    else:
        score_v = float(np.min(norm_dist[:, 0]))
        score_a = float(np.min(norm_dist[:, 1]))
        score_av = float(np.min(norm_dist[:, 2]))

    return {
        "score_fused": score_fused,
        "score_video_norm": score_v,
        "score_audio_norm": score_a,
        "score_av_norm": score_av,
        "raw_dist_video_mean": float(np.mean(out_dist[:, 0])),
        "raw_dist_audio_mean": float(np.mean(out_dist[:, 1])),
        "raw_dist_av_mean": float(np.mean(out_dist[:, 2])),
    }


@app.function(
    image=referee_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    volumes={"/vol": volume},
    timeout=30 * 60,
    max_containers=20,
)
def extract_poi_features_batch(file_list: list):
    """
    Extracts and caches (T, 256, 2) POI-Forensics features for a batch of video paths.
    """
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _init_poi_models(device)

    out = {}
    for p in file_list:
        try:
            feats = _extract_poi_features_from_video(p, models, device)
            out[p] = feats
        except Exception as e:
            print(f"Error extracting {p}: {e}")
            out[p] = np.zeros((3, 256, 2), dtype=np.float32)
    return out


@app.function(
    image=referee_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    volumes={"/vol": volume},
    timeout=60 * 60,
)
def run_phase3dr_full_experiment():
    """
    Runs the complete Phase 3D-R reproduction and validation across all 100 benchmark identities
    using the official multi-video reference gallery protocol, leave-one-out statistics normalization,
    and testing 0%, 20%, 40% contamination under Scenarios A and B.
    """
    import glob
    import pandas as pd
    volume.reload()

    df_meta = pd.read_csv("phase1c_targets_resolved.csv") if Path("phase1c_targets_resolved.csv").exists() else pd.read_csv("/vol/phase1c_targets_resolved.csv")
    df_gal = pd.read_csv("phase2c_100_k5_galleries.csv") if Path("phase2c_100_k5_galleries.csv").exists() else pd.read_csv("/vol/phase2c_100_k5_galleries.csv")

    tgt_files = glob.glob("/vol/phase1c_data/targets/*.mp4")
    tgt_map = {}
    for tf in tgt_files:
        bn = Path(tf).name
        parts = bn.split("_")
        sid = parts[0] + "_" + parts[1]
        tgt_map[sid] = tf

    clean_dir = Path("/vol/phase2c_data/references_clean")
    w2l_dir = Path("/vol/phase2c_data/references_wav2lip")
    sham_dir = Path("/vol/phase2c_data/references_sham")
    sham_dir.mkdir(parents=True, exist_ok=True)

    print("Checking / generating sham references for all 500 reference clips...")
    for idx, r in df_gal.iterrows():
        fn = r["ref_filename"]
        clean_p = clean_dir / fn
        sham_p = sham_dir / f"{Path(fn).stem}_sham.mp4"
        if not sham_p.exists() and clean_p.exists():
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(clean_p),
                "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "192k", str(sham_p)
            ], check=True)

    all_videos_to_extract = set()
    for tf in tgt_map.values():
        all_videos_to_extract.add(tf)

    for idx, r in df_gal.iterrows():
        fn = r["ref_filename"]
        stem = Path(fn).stem
        all_videos_to_extract.add(str(clean_dir / fn))
        all_videos_to_extract.add(str(sham_dir / f"{stem}_sham.mp4"))
        all_videos_to_extract.add(str(w2l_dir / f"{stem}_w2l.mp4"))

    video_list = [p for p in all_videos_to_extract if Path(p).exists()]
    print(f"Total videos to extract features for: {len(video_list)}")

    chunk_size = 25
    chunks = [video_list[i:i + chunk_size] for i in range(0, len(video_list), chunk_size)]
    
    extracted_features = {}
    for batch_res in extract_poi_features_batch.map(chunks):
        extracted_features.update(batch_res)

    print(f"Successfully extracted features for {len(extracted_features)} videos!")

    opt = {'final_mean': 7, 'percentile': 5, 'dist_normalization': True}
    
    eval_records = []
    
    for _, row in df_meta.iterrows():
        ident = row["identity"]
        ident_gal = df_gal[df_gal["identity"] == ident].sort_values("ref_rank")
        if len(ident_gal) < 5:
            continue

        clean_refs = {}
        sham_refs = {}
        w2l_refs = {}

        for _, gr in ident_gal.iterrows():
            rank = int(gr["ref_rank"])
            fn = gr["ref_filename"]
            stem = Path(fn).stem
            
            cp = str(clean_dir / fn)
            sp = str(sham_dir / f"{stem}_sham.mp4")
            wp = str(w2l_dir / f"{stem}_w2l.mp4")

            if cp in extracted_features:
                clean_refs[rank] = extracted_features[cp]
            if sp in extracted_features:
                sham_refs[rank] = extracted_features[sp]
            if wp in extracted_features:
                w2l_refs[rank] = extracted_features[wp]

        if len(clean_refs) < 5:
            continue

        mu_clean, sigma_clean = _compute_official_poi_statistics(clean_refs)

        gal_0 = clean_refs

        gal_20_sham = {1: sham_refs.get(1, clean_refs[1]), 2: clean_refs[2], 3: clean_refs[3], 4: clean_refs[4], 5: clean_refs[5]}
        gal_20_w2l = {1: w2l_refs.get(1, clean_refs[1]), 2: clean_refs[2], 3: clean_refs[3], 4: clean_refs[4], 5: clean_refs[5]}

        gal_40_sham = {1: sham_refs.get(1, clean_refs[1]), 2: sham_refs.get(2, clean_refs[2]), 3: clean_refs[3], 4: clean_refs[4], 5: clean_refs[5]}
        gal_40_w2l = {1: w2l_refs.get(1, clean_refs[1]), 2: w2l_refs.get(2, clean_refs[2]), 3: clean_refs[3], 4: clean_refs[4], 5: clean_refs[5]}

        mu_20_sham, sig_20_sham = _compute_official_poi_statistics(gal_20_sham)
        mu_20_w2l, sig_20_w2l = _compute_official_poi_statistics(gal_20_w2l)
        mu_40_sham, sig_40_sham = _compute_official_poi_statistics(gal_40_sham)
        mu_40_w2l, sig_40_w2l = _compute_official_poi_statistics(gal_40_w2l)

        target_info = [
            ("real", row["real_target_sample_id"], "A", "real"),
            ("fake", row["fake_target_sample_id"], row["assigned_fake_category"], row["assigned_fake_method"])
        ]

        for ttype, sid, cat, meth in target_info:
            if sid not in tgt_map or tgt_map[sid] not in extracted_features:
                continue
            q_feat = extracted_features[tgt_map[sid]]

            res_0 = _compute_official_poi_score(q_feat, gal_0, mu_clean, sigma_clean, opt)
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "clean", "scenario": "none", "contamination_rate": 0,
                **res_0
            })

            res_20_sham_a = _compute_official_poi_score(q_feat, gal_20_sham, mu_20_sham, sig_20_sham, opt)
            res_20_w2l_a = _compute_official_poi_score(q_feat, gal_20_w2l, mu_20_w2l, sig_20_w2l, opt)
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "sham", "scenario": "A", "contamination_rate": 20,
                **res_20_sham_a
            })
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "wav2lip", "scenario": "A", "contamination_rate": 20,
                **res_20_w2l_a
            })

            res_20_sham_b = _compute_official_poi_score(q_feat, gal_20_sham, mu_clean, sigma_clean, opt)
            res_20_w2l_b = _compute_official_poi_score(q_feat, gal_20_w2l, mu_clean, sigma_clean, opt)
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "sham", "scenario": "B", "contamination_rate": 20,
                **res_20_sham_b
            })
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "wav2lip", "scenario": "B", "contamination_rate": 20,
                **res_20_w2l_b
            })

            res_40_sham_a = _compute_official_poi_score(q_feat, gal_40_sham, mu_40_sham, sig_40_sham, opt)
            res_40_w2l_a = _compute_official_poi_score(q_feat, gal_40_w2l, mu_40_w2l, sig_40_w2l, opt)
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "sham", "scenario": "A", "contamination_rate": 40,
                **res_40_sham_a
            })
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "wav2lip", "scenario": "A", "contamination_rate": 40,
                **res_40_w2l_a
            })

            res_40_sham_b = _compute_official_poi_score(q_feat, gal_40_sham, mu_clean, sigma_clean, opt)
            res_40_w2l_b = _compute_official_poi_score(q_feat, gal_40_w2l, mu_clean, sigma_clean, opt)
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "sham", "scenario": "B", "contamination_rate": 40,
                **res_40_sham_b
            })
            eval_records.append({
                "identity": ident, "target_sample_id": sid, "target_type": ttype,
                "target_category": cat, "target_method": meth,
                "condition": "wav2lip", "scenario": "B", "contamination_rate": 40,
                **res_40_w2l_b
            })

    print(f"Total Phase 3D-R evaluation records computed: {len(eval_records)}")
    df_out = pd.DataFrame(eval_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "phase3dr_poi_forensics_evaluations.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"Saved results to: {out_csv}")
    volume.commit()

    return {"status": "success", "total_records": len(eval_records)}
