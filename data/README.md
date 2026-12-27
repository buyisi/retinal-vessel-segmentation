# 准备 DRIVE 数据集

DRIVE 是公开的视网膜血管分割数据集。请从 [DRIVE 官方网站](https://drive.grand-challenge.org/Download/) 按照访问和使用条款自行下载。将解压后的内容放到项目的 `data/DRIVE` 下，保留原始文件名和下列目录结构。

```text
data/
└── DRIVE/
    ├── training/
    │   ├── images/
    │   ├── 1st_manual/
    │   └── mask/
    └── test/
        ├── images/
        └── mask/
```

`images` 存放眼底原图，`1st_manual` 存放人工血管金标，`mask` 存放视野掩膜。视野掩膜只用来限定统计区域，不能替代血管金标。

原始图像、标注和其他数据集文件仅保存在本机，请勿提交到仓库。
