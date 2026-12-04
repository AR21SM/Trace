# Third-Party Components and Datasets

This repository does not redistribute third-party datasets or pretrained model weights. Obtain each component through its official release under its respective license:

- **Referee**: `ewha-mmai/referee` (pinned commit `fed10f8697ed2c14ceb0530b6da9bfed928330b4`, checkpoint `eunsanglee/Referee` on Hugging Face).
- **Synchformer**: Audio-visual synchronization encoder used inside frozen Referee (Iashin et al., ICASSP 2024).
- **Wav2Lip**: Self-driven visual lip-sync generator (`wav2lip.pth`, Prajwal et al., ACM MM 2020).
- **HiFi-GAN**: Neural speech vocoder (`UNIVERSAL_V1`, Kong et al., NeurIPS 2020).
- **FaceNet & ECAPA-TDNN**: Pretrained `facenet-pytorch` (VGGFace2) and SpeechBrain VoxCeleb speaker encoder baselines.
- **FakeAVCeleb v1.2 & VoxCeleb2**: Obtained via their official academic access requests.

Please cite the original authors when using any of the above models or datasets.
