"""Maintained whole-frame and face-restoration reference candidates"""

EXTERNALS = {
    "codeformer": (
        "https://github.com/sczhou/CodeFormer.git",
        "b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b",
    ),
}
CANDIDATES = {
    "RealESRGAN_x4plus": {"kind": "rrdb"},
    "CodeFormer_w05": {"kind": "codeformer", "fidelity": 0.5},
    "CodeFormer_w09": {"kind": "codeformer", "fidelity": 0.9},
}
