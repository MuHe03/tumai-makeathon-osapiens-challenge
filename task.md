你需要实现一个pytorch训练框架，识别一年中的森林破坏区域。

你可以访问的数据在/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/lj/makeathon-challenge-2026/data

现在有：
* annualized AEF embedding：每像素每年一个 64 维向量
* Sentinel-1 / Sentinel-2 影像：年内多时相（每个月）
* 传统检测工具 label：GLAD-S2、GLAD-L、RADD

# 输入

AEF 逐pixel年向量
E_Y ∈ R^64
可再加前后年差分：E_Y - E_{Y-1}、E_{Y+1} - E_Y
这对扰动检测很有帮助，因为“破坏”本质是状态突变

Sentinel-2 年内每月时序

Sentinel-1 年内时序
VV, VH, VV/VH
可加时序差分、局部纹理
雷达对多云地区尤其关键

# 标签

你现有的 GLAD-S2 / GLAD-L / RADD 不是真正“完美真值”，更像弱标签 / noisy labels。
所以不要直接把它们当 gold label

# 模型框架

使用双分支结构：

分支1：AEF 上下文分支

输入：

E_{Y-1}, E_Y, E_{Y+1}

结构：swin transformer，使用预训练权重，第一层换掉

分支 2：S1/S2 时序分支

输入：

T × H × W × C 的 pixel sentinel 1和2

结构：

使用预训练的clay fundation model，load预训练权重

# 融合

把两个分支融合：时序 encoder 后和 AEF token 做 cross-attention，然后接adain，然后concat+MLP。仅在bottleneck做融合。

# decoder

你需要逐层上采样到pixel尺度。要残差连接，将双分支的map concat然后mlp到原通道数。

# 训练目标

输出：

p(disturbed in year Y) per pixel

损失：

BCE / focal loss
对 weak label 做 label smoothing
对 uncertain pixel 设 mask loss = 0

L = L_year + λ L_month + μ L_consistency
L_year: focal BCE
L_month: soft CE
L_consistency: 对同一区域不同增强前后一致

GLAD-S2、GLAD-L、RADD 各自依赖不同传感器和规则，所以它们对扰动类型的敏感性不同。
RADD 基于雷达，通常在多云热带地区更稳定；GLAD-S2 更依赖光学观测质量。你若直接硬拼成单一真值，噪声会很大。更好的办法是：

使用一致性蒸馏

设三个教师：

Teacher 1 = GLAD-S2
Teacher 2 = GLAD-L
Teacher 3 = RADD

学生模型输出 p，训练时：

高一致区域：高权重
低一致区域：低权重
完全冲突区域：忽略或仅做 consistency regularization