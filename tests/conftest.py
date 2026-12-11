import os

# LightGBM 的 OpenMP 线程默认自旋等待，可能抢占随后 econml / joblib 的并行；与实验脚本一致，统一改为被动等待
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
