# 数据审计报告（v1）

> 生成：`src/a_data/audit.py`（可重复运行，结果一致）。原始数据只读；本报告不含本机绝对路径。
> 判定阈值与排序约定固化在 `src/a_data/audit.py` 顶部常量里，随本报告一起冻结。

## 1. 结论

- 原始文件 **1306** 个（`fruits/<类别>/*.jpg`）；坏图 **0** 张；非 RGB **0** 张；非 .jpg 文件 **0** 个。
- 字节级唯一图片 **478** 张（apple 101、banana 97、grape 92、orange 95、pear 93）；`exact` 文件对 **2009** 对。
- `near` 唯一图对 **38** 对——第一档正向 **30**、第一档镜像 **2**、第二档正向 **3**、第二档镜像 **3**（四个数按「图对 × 方向」计）；文件层面 **580** 对。
- 合计 **295** 组，剔除 **860** 张；划分可用图片 **446** 张（各类 85–93 张，见第 2 节）。
- 按主划分口径（每类训练 40、验证 30、其余测试）：训练 200 / 验证 150 / 测试 **96**（apple 23、banana 18、grape 19、orange 15、pear 21）；实际以 `data/splits/split_v1.csv` 为准。交接单按 1306 个文件估算的「测试 956」不成立。
- 剔除只作用于划分清单，**原始文件未删除**。

## 2. 逐类张数

| 类别 | 标签 | 文件数 | 字节级唯一 | 剔除 | 划分可用 | 与交接单起点数据 |
|---|---|---|---|---|---|---|
| apple | 0 | 288 | 101 | 195 | 93 | 一致 |
| banana | 1 | 275 | 97 | 187 | 88 | 一致 |
| grape | 2 | 216 | 92 | 127 | 89 | 一致 |
| orange | 3 | 276 | 95 | 191 | 85 | 一致 |
| pear | 4 | 251 | 93 | 160 | 91 | 一致 |
| **合计** | — | **1306** | **478** | **860** | **446** | — |

## 3. 尺寸分布

| 类别 | 文件数 | 宽 min / max / 均值 | 高 min / max / 均值 | 短边 < 224（预处理会放大） | 平均文件大小 |
|---|---|---|---|---|---|
| apple | 288 | 208 / 381 / 289.2 | 171 / 312 / 228.3 | 206 | 9.6 KB |
| banana | 275 | 199 / 340 / 289.0 | 191 / 327 / 227.9 | 171 | 9.8 KB |
| grape | 216 | 205 / 400 / 288.7 | 178 / 319 / 231.2 | 163 | 13.9 KB |
| orange | 276 | 208 / 340 / 277.2 | 191 / 312 / 239.0 | 149 | 13.3 KB |
| pear | 251 | 206 / 335 / 276.3 | 194 / 317 / 239.9 | 148 | 9.0 KB |
| **全部** | **1306** | 199 / 400 / 284.1 | 171 / 327 / 233.2 | 837 | 11.0 KB |

## 4. 通道与坏图

- 全部图片 `mode=RGB`。
- 坏图 0 张（全部图片完整解码）。
- 类别目录下没有非 .jpg 文件。

## 5. 重复与近似重复图

### 5.1 判定口径

- `exact`：文件字节的 SHA-256 完全相同。
- `near`：在唯一图（每个 SHA-256 取 relpath 顺序上的第一份，共 478 张）之间判定。候选是**全部**唯一图对——同类别与跨类别都在内，共 C(478, 2) = 114003 对，不做哈希预筛；每对测两个方向：**正向**（A 对 B）与**镜像**（A 对左右翻转后的 B，翻转图的 SIFT 特征单独计算）；A 取唯一图序号较小的一张。
- 单个方向的判定依次是：
  1. 匹配：SIFT 特征（遮掉底部 10% 水印条，即灰度行号 >= int(h × 0.9) 的行；每张唯一图只算一次并缓存）+ `BFMatcher(NORM_L2)` 的 Lowe 比值测试（0.75）；匹配点 < 6 记 `few_matches`。
  2. 变换：`estimateAffinePartial2D`（RANSAC，重投影阈值 5 px），每次估计前 `cv2.setRNGSeed(2026)`；估不出记 `no_transform`；缩放不在 0.3–3.3 或旋转 > 30° 记 `bad_transform`。
  3. 像素核验：把 B 变换到 A 的坐标系，在两图前景内部的重叠区比较，得到相关系数 corr、强度归一化后的平均绝对差 nmad、重叠区占 A 前景的比例 overlap_a 与占 B 前景的比例 overlap_b（重叠区面积按缩放的平方换算到 B 坐标系再除以 B 前景面积；两图的腐蚀核尺寸不同，这个比例可以略大于 1）；核验区域为空记 `small_overlap`。
  4. 档位：**第一档 `near_t1`**——匹配点 >= 8、corr >= 0.9、nmad <= 10、overlap_a >= 20%，即同一张照片的不同裁剪 / 缩放 / 压缩 / 镜像；**第二档 `near_t2`**——内点 >= 6、corr >= 0.8、nmad <= 15、max(overlap_a, overlap_b) >= 80%，即修图衍生版本（一张图的画面 >= 80% 能在另一张里对上）。第一档优先于第二档；两档都不过时，overlap_a < 20% 记 `small_overlap`，否则记 `rejected`。
- `score`：`exact` 记 0；`near` 记该唯一图对对齐后强度归一化的平均绝对差（0–255，越小越像）。

### 5.2 为什么不用感知哈希直接判

本数据集里有大量构图相近的图片（白底、水果居中的棚拍图，以及用同一批抠图素材拼出的合成图），感知哈希（dHash / pHash 距离取小者）在两个方向上都不可靠：

- **误判**：构图相同、水果不同的图，哈希距离可以低到 3。全部 114003 对唯一图对里哈希距离 <= 10 的有 186 对，其中只有 15 对通过 SIFT + 像素核验，其余 171 对是不同的图片。
- **漏判**：检出的 38 对近似重复里，感知哈希距离最小 4、中位 13、最大 33；其中 **23** 对的哈希距离 > 10，只靠哈希会漏掉。

### 5.3 核验统计

候选唯一图对共 **114003** 对（同类别 22635 对、跨类别 91368 对），每个图对测正向与镜像两个方向，共 228006 个方向的结论：

| 结论 | 正向 | 镜像 | 含义 |
|---|---|---|---|
| `near_t1` | 30 | 2 | 通过（第一档）：同一张照片的不同裁剪 / 缩放 / 压缩 / 镜像 |
| `near_t2` | 3 | 3 | 通过（第二档）：修图衍生版本，一张图的画面 >= 80% 能在另一张里对上 |
| `rejected` | 1264 | 1357 | 估计出了变换，但像素核验没过两档的线：不同图 |
| `few_matches` | 86005 | 86321 | 匹配点 < 6，不估计变换 |
| `no_transform` | 0 | 0 | RANSAC 没找到一致变换 |
| `bad_transform` | 26376 | 26038 | 变换的缩放 / 旋转超出合理范围 |
| `small_overlap` | 325 | 282 | 核验区域为空；或两档都没过且重叠区占 A 前景 < 20% |
| **合计** | **114003** | **114003** | — |

- 进入像素核验的 3266 个方向里，内点 < 6 的有 3173 个，其中通过 0 个（第二档要求内点 >= 6）；内点 >= 6 的 93 个里通过 38 个。
- 跨类别图对两个方向通过 **0** 对（应为 0：同一张照片不应出现在两个类别目录下）。
- 对照组：300 对随机唯一图对（`np.random.default_rng(2026)` 抽样），走同一套判定（正向、镜像各测一次）：通过 **0** 对；正向方向分布 `rejected` 3、`few_matches` 217、`bad_transform` 78、`small_overlap` 2；镜像方向分布 `rejected` 4、`few_matches` 218、`bad_transform` 78。
- 关键点少于 20 的唯一图 **11** 张（SIFT 证据薄弱，它们即使有重复版本也很难靠特征匹配发现）：`fruits/apple/16.jpg`（10）、`fruits/banana/115.jpg`（11）、`fruits/banana/119.jpg`（14）、`fruits/banana/148.jpg`（6）、`fruits/banana/149.jpg`（18）、`fruits/banana/224.jpg`（3）、`fruits/pear/134.jpg`（18）、`fruits/pear/145.jpg`（10）、`fruits/pear/155.jpg`（15）、`fruits/pear/177.jpg`（17）、`fruits/pear/33.jpg`（15）

### 5.4 去重决定

每组保留文件名最小的一张，其余从划分清单剔除（原始文件保留）。组内图对明细见 `data/audit/duplicates_v1.csv`。

| 保留 | 剔除 | 组内图对数 | 类型 | 证据 | 最小 score |
|---|---|---|---|---|---|
| `fruits/apple/0.jpg` | `fruits/apple/213.jpg`<br>`fruits/apple/244.jpg`<br>`fruits/apple/251.jpg`<br>`fruits/apple/47.jpg`<br>`fruits/apple/63.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/apple/1.jpg` | `fruits/apple/145.jpg`<br>`fruits/apple/153.jpg`<br>`fruits/apple/197.jpg`<br>`fruits/apple/210.jpg`<br>`fruits/apple/250.jpg`<br>`fruits/apple/277.jpg`<br>`fruits/apple/48.jpg`<br>`fruits/apple/64.jpg`<br>`fruits/apple/70.jpg`<br>`fruits/apple/74.jpg` | 55 | exact、near | `fruits/apple/1.jpg` ↔ `fruits/apple/153.jpg`：第二档，正向，corr 0.838、nmad 14.22、重叠 a/b 0.919/0.947、内点/匹配点 7/7 | 0 |
| `fruits/apple/10.jpg` | `fruits/apple/146.jpg`<br>`fruits/apple/194.jpg`<br>`fruits/apple/2.jpg`<br>`fruits/apple/35.jpg`<br>`fruits/apple/59.jpg`<br>`fruits/apple/61.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/apple/100.jpg` | `fruits/apple/107.jpg`<br>`fruits/apple/115.jpg`<br>`fruits/apple/116.jpg`<br>`fruits/apple/142.jpg`<br>`fruits/apple/150.jpg`<br>`fruits/apple/152.jpg`<br>`fruits/apple/158.jpg`<br>`fruits/apple/161.jpg`<br>`fruits/apple/175.jpg`<br>`fruits/apple/18.jpg`<br>`fruits/apple/21.jpg`<br>`fruits/apple/216.jpg`<br>`fruits/apple/220.jpg`<br>`fruits/apple/224.jpg`<br>`fruits/apple/225.jpg`<br>`fruits/apple/280.jpg`<br>`fruits/apple/281.jpg`<br>`fruits/apple/41.jpg`<br>`fruits/apple/6.jpg`<br>`fruits/apple/67.jpg`<br>`fruits/apple/68.jpg`<br>`fruits/apple/73.jpg`<br>`fruits/apple/75.jpg`<br>`fruits/apple/83.jpg` | 300 | exact、near | `fruits/apple/100.jpg` ↔ `fruits/apple/107.jpg`：第一档，正向，corr 0.992、nmad 2.86、重叠 a/b 0.999/0.950、内点/匹配点 17/19<br>`fruits/apple/100.jpg` ↔ `fruits/apple/115.jpg`：第一档，正向，corr 0.993、nmad 2.71、重叠 a/b 0.982/1.001、内点/匹配点 27/28<br>`fruits/apple/107.jpg` ↔ `fruits/apple/115.jpg`：第一档，正向，corr 0.995、nmad 2.22、重叠 a/b 0.913/0.978、内点/匹配点 17/20 | 0 |
| `fruits/apple/102.jpg` | `fruits/apple/130.jpg`<br>`fruits/apple/141.jpg`<br>`fruits/apple/160.jpg`<br>`fruits/apple/180.jpg`<br>`fruits/apple/39.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/apple/103.jpg` | `fruits/apple/184.jpg`<br>`fruits/apple/36.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/104.jpg` | `fruits/apple/139.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/105.jpg` | `fruits/apple/138.jpg`<br>`fruits/apple/38.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/106.jpg` | `fruits/apple/127.jpg`<br>`fruits/apple/143.jpg`<br>`fruits/apple/40.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/109.jpg` | `fruits/apple/84.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/11.jpg` | `fruits/apple/117.jpg`<br>`fruits/apple/14.jpg`<br>`fruits/apple/80.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/110.jpg` | `fruits/apple/174.jpg`<br>`fruits/apple/195.jpg`<br>`fruits/apple/24.jpg`<br>`fruits/apple/252.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/apple/111.jpg` | `fruits/apple/240.jpg`<br>`fruits/apple/247.jpg`<br>`fruits/apple/26.jpg`<br>`fruits/apple/32.jpg`<br>`fruits/apple/53.jpg`<br>`fruits/apple/55.jpg`<br>`fruits/apple/86.jpg` | 28 | exact | 字节级相同 | 0 |
| `fruits/apple/112.jpg` | `fruits/apple/242.jpg`<br>`fruits/apple/29.jpg` | 3 | exact、near | `fruits/apple/112.jpg` ↔ `fruits/apple/242.jpg`：第一档，正向，corr 0.974、nmad 6.74、重叠 a/b 0.769/0.967、内点/匹配点 67/70 | 0 |
| `fruits/apple/113.jpg` | `fruits/apple/9.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/114.jpg` | `fruits/apple/223.jpg`<br>`fruits/apple/23.jpg`<br>`fruits/apple/79.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/118.jpg` | `fruits/apple/13.jpg`<br>`fruits/apple/253.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/119.jpg` | `fruits/apple/126.jpg`<br>`fruits/apple/19.jpg`<br>`fruits/apple/278.jpg`<br>`fruits/apple/69.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/apple/12.jpg` | `fruits/apple/255.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/120.jpg` | `fruits/apple/208.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/121.jpg` | `fruits/apple/191.jpg`<br>`fruits/apple/235.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/122.jpg` | `fruits/apple/206.jpg`<br>`fruits/apple/239.jpg`<br>`fruits/apple/95.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/124.jpg` | `fruits/apple/188.jpg`<br>`fruits/apple/92.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/125.jpg` | `fruits/apple/169.jpg`<br>`fruits/apple/171.jpg`<br>`fruits/apple/202.jpg`<br>`fruits/apple/203.jpg`<br>`fruits/apple/267.jpg` | 15 | exact、near | `fruits/apple/125.jpg` ↔ `fruits/apple/171.jpg`：第一档，正向，corr 0.984、nmad 6.95、重叠 a/b 0.982/0.860、内点/匹配点 66/69 | 0 |
| `fruits/apple/128.jpg` | `fruits/apple/182.jpg`<br>`fruits/apple/219.jpg`<br>`fruits/apple/226.jpg`<br>`fruits/apple/276.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/apple/129.jpg` | `fruits/apple/218.jpg`<br>`fruits/apple/72.jpg`<br>`fruits/apple/78.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/131.jpg` | `fruits/apple/151.jpg`<br>`fruits/apple/183.jpg`<br>`fruits/apple/221.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/133.jpg` | `fruits/apple/196.jpg`<br>`fruits/apple/241.jpg`<br>`fruits/apple/27.jpg`<br>`fruits/apple/3.jpg`<br>`fruits/apple/52.jpg`<br>`fruits/apple/62.jpg`<br>`fruits/apple/8.jpg`<br>`fruits/apple/87.jpg` | 36 | exact、near | `fruits/apple/133.jpg` ↔ `fruits/apple/8.jpg`：第一档，正向，corr 0.989、nmad 4.72、重叠 a/b 0.998/0.992、内点/匹配点 125/126 | 0 |
| `fruits/apple/134.jpg` | `fruits/apple/246.jpg`<br>`fruits/apple/28.jpg`<br>`fruits/apple/4.jpg`<br>`fruits/apple/51.jpg`<br>`fruits/apple/65.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/apple/135.jpg` | `fruits/apple/193.jpg`<br>`fruits/apple/49.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/136.jpg` | `fruits/apple/256.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/137.jpg` | `fruits/apple/15.jpg`<br>`fruits/apple/178.jpg`<br>`fruits/apple/192.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/140.jpg` | `fruits/apple/37.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/144.jpg` | `fruits/apple/96.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/147.jpg` | `fruits/apple/31.jpg`<br>`fruits/apple/56.jpg`<br>`fruits/apple/7.jpg`<br>`fruits/apple/99.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/apple/148.jpg` | `fruits/apple/212.jpg`<br>`fruits/apple/268.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/149.jpg` | `fruits/apple/42.jpg`<br>`fruits/apple/5.jpg`<br>`fruits/apple/50.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/154.jpg` | `fruits/apple/159.jpg`<br>`fruits/apple/185.jpg`<br>`fruits/apple/222.jpg`<br>`fruits/apple/279.jpg`<br>`fruits/apple/76.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/apple/155.jpg` | `fruits/apple/156.jpg`<br>`fruits/apple/181.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/157.jpg` | `fruits/apple/217.jpg`<br>`fruits/apple/227.jpg`<br>`fruits/apple/77.jpg`<br>`fruits/apple/89.jpg` | 10 | exact、near | `fruits/apple/157.jpg` ↔ `fruits/apple/89.jpg`：第二档，正向，corr 0.894、nmad 10.79、重叠 a/b 0.988/0.419、内点/匹配点 6/10 | 0 |
| `fruits/apple/16.jpg` | `fruits/apple/20.jpg`<br>`fruits/apple/66.jpg`<br>`fruits/apple/82.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/162.jpg` | `fruits/apple/189.jpg`<br>`fruits/apple/237.jpg`<br>`fruits/apple/93.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/163.jpg` | `fruits/apple/230.jpg`<br>`fruits/apple/236.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/164.jpg` | `fruits/apple/186.jpg`<br>`fruits/apple/238.jpg`<br>`fruits/apple/90.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/165.jpg` | `fruits/apple/232.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/167.jpg` | `fruits/apple/190.jpg`<br>`fruits/apple/228.jpg`<br>`fruits/apple/273.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/176.jpg` | `fruits/apple/22.jpg`<br>`fruits/apple/254.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/177.jpg` | `fruits/apple/245.jpg`<br>`fruits/apple/257.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/187.jpg` | `fruits/apple/234.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/199.jpg` | `fruits/apple/266.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/200.jpg` | `fruits/apple/248.jpg`<br>`fruits/apple/249.jpg`<br>`fruits/apple/25.jpg`<br>`fruits/apple/264.jpg`<br>`fruits/apple/33.jpg`<br>`fruits/apple/46.jpg`<br>`fruits/apple/57.jpg`<br>`fruits/apple/88.jpg` | 36 | exact、near | `fruits/apple/200.jpg` ↔ `fruits/apple/249.jpg`：第一档，正向，corr 0.995、nmad 2.06、重叠 a/b 0.999/0.933、内点/匹配点 17/18 | 0 |
| `fruits/apple/211.jpg` | `fruits/apple/269.jpg`<br>`fruits/apple/45.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/215.jpg` | `fruits/apple/43.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/229.jpg` | `fruits/apple/262.jpg`<br>`fruits/apple/272.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/231.jpg` | `fruits/apple/258.jpg`<br>`fruits/apple/270.jpg`<br>`fruits/apple/282.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/233.jpg` | `fruits/apple/259.jpg`<br>`fruits/apple/286.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/apple/243.jpg` | `fruits/apple/34.jpg`<br>`fruits/apple/58.jpg`<br>`fruits/apple/60.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/apple/260.jpg` | `fruits/apple/283.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/263.jpg` | `fruits/apple/274.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/apple/271.jpg` | `fruits/apple/285.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/0.jpg` | `fruits/banana/10.jpg`<br>`fruits/banana/106.jpg`<br>`fruits/banana/135.jpg`<br>`fruits/banana/140.jpg`<br>`fruits/banana/255.jpg`<br>`fruits/banana/61.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/banana/1.jpg` | `fruits/banana/252.jpg`<br>`fruits/banana/258.jpg`<br>`fruits/banana/92.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/100.jpg` | `fruits/banana/124.jpg`<br>`fruits/banana/128.jpg`<br>`fruits/banana/196.jpg`<br>`fruits/banana/219.jpg`<br>`fruits/banana/53.jpg`<br>`fruits/banana/70.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/banana/101.jpg` | `fruits/banana/58.jpg`<br>`fruits/banana/67.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/103.jpg` | `fruits/banana/112.jpg`<br>`fruits/banana/253.jpg`<br>`fruits/banana/3.jpg`<br>`fruits/banana/64.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/banana/104.jpg` | `fruits/banana/257.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/105.jpg` | `fruits/banana/212.jpg`<br>`fruits/banana/217.jpg`<br>`fruits/banana/225.jpg`<br>`fruits/banana/54.jpg`<br>`fruits/banana/78.jpg`<br>`fruits/banana/82.jpg` | 21 | exact、near | `fruits/banana/105.jpg` ↔ `fruits/banana/217.jpg`：第一档，正向，corr 0.985、nmad 5.59、重叠 a/b 0.647/0.965、内点/匹配点 31/39 | 0 |
| `fruits/banana/107.jpg` | `fruits/banana/131.jpg`<br>`fruits/banana/198.jpg`<br>`fruits/banana/215.jpg`<br>`fruits/banana/259.jpg`<br>`fruits/banana/40.jpg`<br>`fruits/banana/57.jpg`<br>`fruits/banana/63.jpg`<br>`fruits/banana/79.jpg` | 36 | exact | 字节级相同 | 0 |
| `fruits/banana/108.jpg` | `fruits/banana/95.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/11.jpg` | `fruits/banana/89.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/110.jpg` | `fruits/banana/62.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/111.jpg` | `fruits/banana/221.jpg`<br>`fruits/banana/37.jpg`<br>`fruits/banana/55.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/113.jpg` | `fruits/banana/139.jpg`<br>`fruits/banana/176.jpg`<br>`fruits/banana/254.jpg`<br>`fruits/banana/261.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/banana/114.jpg` | `fruits/banana/134.jpg`<br>`fruits/banana/44.jpg`<br>`fruits/banana/87.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/115.jpg` | `fruits/banana/166.jpg`<br>`fruits/banana/43.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/116.jpg` | `fruits/banana/42.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/117.jpg` | `fruits/banana/45.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/118.jpg` | `fruits/banana/15.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/12.jpg` | `fruits/banana/7.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/120.jpg` | `fruits/banana/170.jpg`<br>`fruits/banana/193.jpg`<br>`fruits/banana/211.jpg`<br>`fruits/banana/28.jpg`<br>`fruits/banana/32.jpg`<br>`fruits/banana/41.jpg`<br>`fruits/banana/48.jpg`<br>`fruits/banana/59.jpg`<br>`fruits/banana/68.jpg` | 45 | exact | 字节级相同 | 0 |
| `fruits/banana/121.jpg` | `fruits/banana/127.jpg`<br>`fruits/banana/173.jpg`<br>`fruits/banana/195.jpg`<br>`fruits/banana/201.jpg`<br>`fruits/banana/210.jpg`<br>`fruits/banana/216.jpg`<br>`fruits/banana/39.jpg`<br>`fruits/banana/52.jpg`<br>`fruits/banana/69.jpg`<br>`fruits/banana/96.jpg` | 55 | exact | 字节级相同 | 0 |
| `fruits/banana/122.jpg` | `fruits/banana/197.jpg`<br>`fruits/banana/56.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/123.jpg` | `fruits/banana/171.jpg`<br>`fruits/banana/71.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/125.jpg` | `fruits/banana/126.jpg`<br>`fruits/banana/172.jpg`<br>`fruits/banana/192.jpg`<br>`fruits/banana/24.jpg`<br>`fruits/banana/30.jpg`<br>`fruits/banana/99.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/banana/129.jpg` | `fruits/banana/194.jpg`<br>`fruits/banana/26.jpg`<br>`fruits/banana/34.jpg`<br>`fruits/banana/66.jpg`<br>`fruits/banana/97.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/banana/13.jpg` | `fruits/banana/46.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/130.jpg` | `fruits/banana/146.jpg`<br>`fruits/banana/218.jpg`<br>`fruits/banana/226.jpg`<br>`fruits/banana/49.jpg`<br>`fruits/banana/98.jpg` | 15 | exact、near | `fruits/banana/130.jpg` ↔ `fruits/banana/146.jpg`：第一档，正向，corr 0.995、nmad 1.83、重叠 a/b 0.882/0.871、内点/匹配点 46/49 | 0 |
| `fruits/banana/132.jpg` | `fruits/banana/14.jpg`<br>`fruits/banana/84.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/136.jpg` | `fruits/banana/175.jpg`<br>`fruits/banana/23.jpg`<br>`fruits/banana/4.jpg`<br>`fruits/banana/85.jpg`<br>`fruits/banana/9.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/banana/137.jpg` | `fruits/banana/17.jpg`<br>`fruits/banana/177.jpg`<br>`fruits/banana/20.jpg`<br>`fruits/banana/88.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/banana/138.jpg` | `fruits/banana/143.jpg`<br>`fruits/banana/179.jpg`<br>`fruits/banana/19.jpg`<br>`fruits/banana/2.jpg`<br>`fruits/banana/203.jpg`<br>`fruits/banana/222.jpg`<br>`fruits/banana/223.jpg`<br>`fruits/banana/260.jpg`<br>`fruits/banana/36.jpg`<br>`fruits/banana/38.jpg`<br>`fruits/banana/94.jpg` | 48 | exact、near | `fruits/banana/138.jpg` ↔ `fruits/banana/203.jpg`：第二档，镜像，corr 0.852、nmad 7.94、重叠 a/b 0.947/0.948、内点/匹配点 7/13<br>`fruits/banana/143.jpg` ↔ `fruits/banana/203.jpg`：第一档，正向，corr 0.995、nmad 1.53、重叠 a/b 0.934/0.947、内点/匹配点 29/35 | 0 |
| `fruits/banana/141.jpg` | `fruits/banana/93.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/147.jpg` | `fruits/banana/150.jpg`<br>`fruits/banana/182.jpg`<br>`fruits/banana/186.jpg`<br>`fruits/banana/281.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/banana/148.jpg` | `fruits/banana/151.jpg`<br>`fruits/banana/72.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/149.jpg` | `fruits/banana/185.jpg`<br>`fruits/banana/188.jpg`<br>`fruits/banana/75.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/152.jpg` | `fruits/banana/189.jpg`<br>`fruits/banana/74.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/153.jpg` | `fruits/banana/155.jpg`<br>`fruits/banana/180.jpg`<br>`fruits/banana/181.jpg`<br>`fruits/banana/191.jpg`<br>`fruits/banana/276.jpg`<br>`fruits/banana/73.jpg`<br>`fruits/banana/76.jpg` | 28 | exact、near | `fruits/banana/153.jpg` ↔ `fruits/banana/155.jpg`：第一档，正向，corr 0.994、nmad 2.53、重叠 a/b 0.998/0.812、内点/匹配点 110/117 | 0 |
| `fruits/banana/154.jpg` | `fruits/banana/77.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/158.jpg` | `fruits/banana/247.jpg`<br>`fruits/banana/266.jpg`<br>`fruits/banana/272.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/159.jpg` | `fruits/banana/265.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/16.jpg` | `fruits/banana/21.jpg`<br>`fruits/banana/65.jpg`<br>`fruits/banana/8.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/160.jpg` | `fruits/banana/161.jpg`<br>`fruits/banana/204.jpg`<br>`fruits/banana/205.jpg`<br>`fruits/banana/208.jpg`<br>`fruits/banana/228.jpg`<br>`fruits/banana/229.jpg`<br>`fruits/banana/235.jpg`<br>`fruits/banana/245.jpg`<br>`fruits/banana/248.jpg`<br>`fruits/banana/249.jpg`<br>`fruits/banana/270.jpg`<br>`fruits/banana/271.jpg` | 78 | exact、near | `fruits/banana/160.jpg` ↔ `fruits/banana/161.jpg`：第一档，正向，corr 0.986、nmad 5.45、重叠 a/b 1.000/0.770、内点/匹配点 276/278<br>`fruits/banana/160.jpg` ↔ `fruits/banana/204.jpg`：第一档，正向，corr 0.988、nmad 3.92、重叠 a/b 0.703/0.995、内点/匹配点 170/177<br>`fruits/banana/161.jpg` ↔ `fruits/banana/204.jpg`：第一档，正向，corr 0.975、nmad 4.55、重叠 a/b 0.541/0.994、内点/匹配点 149/151 | 0 |
| `fruits/banana/169.jpg` | `fruits/banana/50.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/174.jpg` | `fruits/banana/6.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/178.jpg` | `fruits/banana/256.jpg`<br>`fruits/banana/90.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/18.jpg` | `fruits/banana/262.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/183.jpg` | `fruits/banana/184.jpg`<br>`fruits/banana/277.jpg`<br>`fruits/banana/280.jpg` | 6 | exact、near | `fruits/banana/183.jpg` ↔ `fruits/banana/184.jpg`：第一档，正向，corr 0.926、nmad 4.47、重叠 a/b 0.568/0.790、内点/匹配点 64/66 | 0 |
| `fruits/banana/187.jpg` | `fruits/banana/279.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/199.jpg` | `fruits/banana/83.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/202.jpg` | `fruits/banana/227.jpg`<br>`fruits/banana/80.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/206.jpg` | `fruits/banana/231.jpg`<br>`fruits/banana/237.jpg`<br>`fruits/banana/251.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/banana/207.jpg` | `fruits/banana/232.jpg`<br>`fruits/banana/239.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/209.jpg` | `fruits/banana/241.jpg`<br>`fruits/banana/273.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/22.jpg` | `fruits/banana/91.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/220.jpg` | `fruits/banana/51.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/230.jpg` | `fruits/banana/274.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/233.jpg` | `fruits/banana/234.jpg`<br>`fruits/banana/246.jpg`<br>`fruits/banana/269.jpg`<br>`fruits/banana/275.jpg` | 10 | exact、near | `fruits/banana/233.jpg` ↔ `fruits/banana/246.jpg`：第一档，正向，corr 0.994、nmad 3.37、重叠 a/b 0.760/0.983、内点/匹配点 150/160 | 0 |
| `fruits/banana/236.jpg` | `fruits/banana/250.jpg`<br>`fruits/banana/267.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/banana/238.jpg` | `fruits/banana/264.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/244.jpg` | `fruits/banana/268.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/banana/29.jpg` | `fruits/banana/35.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/0.jpg` | `fruits/grape/107.jpg`<br>`fruits/grape/108.jpg`<br>`fruits/grape/179.jpg`<br>`fruits/grape/36.jpg`<br>`fruits/grape/48.jpg`<br>`fruits/grape/6.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/grape/1.jpg` | `fruits/grape/82.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/10.jpg` | `fruits/grape/199.jpg`<br>`fruits/grape/46.jpg`<br>`fruits/grape/49.jpg`<br>`fruits/grape/52.jpg`<br>`fruits/grape/77.jpg`<br>`fruits/grape/93.jpg` | 21 | exact、near | `fruits/grape/10.jpg` ↔ `fruits/grape/52.jpg`：第一档，正向，corr 0.990、nmad 4.30、重叠 a/b 0.999/0.993、内点/匹配点 199/211 | 0 |
| `fruits/grape/100.jpg` | `fruits/grape/165.jpg`<br>`fruits/grape/172.jpg`<br>`fruits/grape/211.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/101.jpg` | `fruits/grape/117.jpg`<br>`fruits/grape/141.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/102.jpg` | `fruits/grape/175.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/104.jpg` | `fruits/grape/176.jpg`<br>`fruits/grape/89.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/105.jpg` | `fruits/grape/110.jpg`<br>`fruits/grape/178.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/106.jpg` | `fruits/grape/155.jpg`<br>`fruits/grape/177.jpg`<br>`fruits/grape/85.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/109.jpg` | `fruits/grape/3.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/11.jpg` | `fruits/grape/198.jpg`<br>`fruits/grape/47.jpg`<br>`fruits/grape/64.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/111.jpg` | `fruits/grape/37.jpg`<br>`fruits/grape/50.jpg`<br>`fruits/grape/70.jpg`<br>`fruits/grape/79.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/grape/112.jpg` | `fruits/grape/174.jpg`<br>`fruits/grape/2.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/113.jpg` | `fruits/grape/154.jpg`<br>`fruits/grape/5.jpg`<br>`fruits/grape/51.jpg`<br>`fruits/grape/60.jpg`<br>`fruits/grape/69.jpg`<br>`fruits/grape/7.jpg`<br>`fruits/grape/76.jpg`<br>`fruits/grape/78.jpg`<br>`fruits/grape/87.jpg` | 45 | exact | 字节级相同 | 0 |
| `fruits/grape/115.jpg` | `fruits/grape/139.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/116.jpg` | `fruits/grape/121.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/118.jpg` | `fruits/grape/142.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/119.jpg` | `fruits/grape/161.jpg`<br>`fruits/grape/169.jpg`<br>`fruits/grape/209.jpg`<br>`fruits/grape/98.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/grape/120.jpg` | `fruits/grape/159.jpg`<br>`fruits/grape/195.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/122.jpg` | `fruits/grape/183.jpg`<br>`fruits/grape/197.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/123.jpg` | `fruits/grape/145.jpg`<br>`fruits/grape/162.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/124.jpg` | `fruits/grape/148.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/126.jpg` | `fruits/grape/96.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/127.jpg` | `fruits/grape/170.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/128.jpg` | `fruits/grape/213.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/129.jpg` | `fruits/grape/168.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/13.jpg` | `fruits/grape/20.jpg`<br>`fruits/grape/200.jpg`<br>`fruits/grape/42.jpg`<br>`fruits/grape/75.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/grape/131.jpg` | `fruits/grape/205.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/132.jpg` | `fruits/grape/134.jpg`<br>`fruits/grape/18.jpg`<br>`fruits/grape/22.jpg`<br>`fruits/grape/44.jpg`<br>`fruits/grape/55.jpg`<br>`fruits/grape/71.jpg`<br>`fruits/grape/94.jpg` | 28 | exact、near | `fruits/grape/132.jpg` ↔ `fruits/grape/134.jpg`：第一档，正向，corr 0.994、nmad 3.49、重叠 a/b 0.979/0.998、内点/匹配点 121/125 | 0 |
| `fruits/grape/133.jpg` | `fruits/grape/23.jpg`<br>`fruits/grape/59.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/136.jpg` | `fruits/grape/32.jpg`<br>`fruits/grape/57.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/137.jpg` | `fruits/grape/150.jpg`<br>`fruits/grape/26.jpg`<br>`fruits/grape/31.jpg`<br>`fruits/grape/58.jpg`<br>`fruits/grape/65.jpg`<br>`fruits/grape/88.jpg` | 21 | exact、near | `fruits/grape/137.jpg` ↔ `fruits/grape/150.jpg`：第一档，正向，corr 0.987、nmad 5.43、重叠 a/b 1.000/0.985、内点/匹配点 287/293 | 0 |
| `fruits/grape/14.jpg` | `fruits/grape/45.jpg`<br>`fruits/grape/91.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/140.jpg` | `fruits/grape/167.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/143.jpg` | `fruits/grape/163.jpg`<br>`fruits/grape/214.jpg`<br>`fruits/grape/99.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/146.jpg` | `fruits/grape/204.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/147.jpg` | `fruits/grape/160.jpg`<br>`fruits/grape/193.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/151.jpg` | `fruits/grape/61.jpg`<br>`fruits/grape/66.jpg`<br>`fruits/grape/81.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/152.jpg` | `fruits/grape/202.jpg`<br>`fruits/grape/39.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/153.jpg` | `fruits/grape/40.jpg`<br>`fruits/grape/62.jpg`<br>`fruits/grape/86.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/156.jpg` | `fruits/grape/173.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/158.jpg` | `fruits/grape/97.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/16.jpg` | `fruits/grape/19.jpg`<br>`fruits/grape/201.jpg`<br>`fruits/grape/73.jpg`<br>`fruits/grape/95.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/grape/17.jpg` | `fruits/grape/67.jpg`<br>`fruits/grape/90.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/187.jpg` | `fruits/grape/28.jpg`<br>`fruits/grape/33.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/188.jpg` | `fruits/grape/25.jpg`<br>`fruits/grape/34.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/189.jpg` | `fruits/grape/24.jpg`<br>`fruits/grape/30.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/grape/191.jpg` | `fruits/grape/29.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/203.jpg` | `fruits/grape/38.jpg`<br>`fruits/grape/4.jpg`<br>`fruits/grape/74.jpg`<br>`fruits/grape/80.jpg`<br>`fruits/grape/84.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/grape/21.jpg` | `fruits/grape/92.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/grape/41.jpg` | `fruits/grape/43.jpg`<br>`fruits/grape/63.jpg`<br>`fruits/grape/9.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/grape/8.jpg` | `fruits/grape/83.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/0.jpg` | `fruits/orange/1.jpg`<br>`fruits/orange/111.jpg`<br>`fruits/orange/126.jpg`<br>`fruits/orange/127.jpg`<br>`fruits/orange/142.jpg`<br>`fruits/orange/172.jpg`<br>`fruits/orange/36.jpg`<br>`fruits/orange/38.jpg`<br>`fruits/orange/70.jpg` | 45 | exact、near | `fruits/orange/0.jpg` ↔ `fruits/orange/1.jpg`：第一档，正向，corr 0.965、nmad 7.05、重叠 a/b 0.871/1.032、内点/匹配点 82/91<br>`fruits/orange/0.jpg` ↔ `fruits/orange/126.jpg`：第一档，正向，corr 0.980、nmad 5.82、重叠 a/b 0.937/1.022、内点/匹配点 128/132<br>`fruits/orange/1.jpg` ↔ `fruits/orange/126.jpg`：第一档，正向，corr 0.979、nmad 6.02、重叠 a/b 0.998/0.920、内点/匹配点 145/151 | 0 |
| `fruits/orange/10.jpg` | `fruits/orange/136.jpg`<br>`fruits/orange/96.jpg` | 3 | exact、near | `fruits/orange/10.jpg` ↔ `fruits/orange/136.jpg`：第一档，正向，corr 0.991、nmad 2.86、重叠 a/b 0.992/1.000、内点/匹配点 110/115 | 0 |
| `fruits/orange/100.jpg` | `fruits/orange/107.jpg`<br>`fruits/orange/206.jpg`<br>`fruits/orange/5.jpg`<br>`fruits/orange/71.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/101.jpg` | `fruits/orange/161.jpg`<br>`fruits/orange/208.jpg`<br>`fruits/orange/91.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/102.jpg` | `fruits/orange/171.jpg`<br>`fruits/orange/237.jpg`<br>`fruits/orange/44.jpg`<br>`fruits/orange/67.jpg`<br>`fruits/orange/83.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/orange/103.jpg` | `fruits/orange/188.jpg`<br>`fruits/orange/209.jpg`<br>`fruits/orange/234.jpg`<br>`fruits/orange/62.jpg`<br>`fruits/orange/93.jpg`<br>`fruits/orange/98.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/orange/104.jpg` | `fruits/orange/143.jpg`<br>`fruits/orange/235.jpg`<br>`fruits/orange/60.jpg`<br>`fruits/orange/97.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/105.jpg` | `fruits/orange/173.jpg`<br>`fruits/orange/224.jpg`<br>`fruits/orange/45.jpg`<br>`fruits/orange/61.jpg`<br>`fruits/orange/69.jpg`<br>`fruits/orange/79.jpg`<br>`fruits/orange/8.jpg` | 28 | exact | 字节级相同 | 0 |
| `fruits/orange/106.jpg` | `fruits/orange/110.jpg`<br>`fruits/orange/170.jpg`<br>`fruits/orange/40.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/108.jpg` | `fruits/orange/226.jpg`<br>`fruits/orange/267.jpg`<br>`fruits/orange/43.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/11.jpg` | `fruits/orange/114.jpg`<br>`fruits/orange/152.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/112.jpg` | `fruits/orange/144.jpg`<br>`fruits/orange/169.jpg`<br>`fruits/orange/222.jpg`<br>`fruits/orange/264.jpg`<br>`fruits/orange/47.jpg`<br>`fruits/orange/6.jpg`<br>`fruits/orange/82.jpg` | 28 | exact | 字节级相同 | 0 |
| `fruits/orange/113.jpg` | `fruits/orange/78.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/115.jpg` | `fruits/orange/150.jpg`<br>`fruits/orange/214.jpg`<br>`fruits/orange/266.jpg`<br>`fruits/orange/28.jpg`<br>`fruits/orange/57.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/orange/116.jpg` | `fruits/orange/218.jpg`<br>`fruits/orange/26.jpg`<br>`fruits/orange/55.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/117.jpg` | `fruits/orange/154.jpg`<br>`fruits/orange/219.jpg`<br>`fruits/orange/25.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/118.jpg` | `fruits/orange/153.jpg`<br>`fruits/orange/221.jpg`<br>`fruits/orange/24.jpg`<br>`fruits/orange/54.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/119.jpg` | `fruits/orange/220.jpg`<br>`fruits/orange/223.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/12.jpg` | `fruits/orange/137.jpg`<br>`fruits/orange/138.jpg`<br>`fruits/orange/167.jpg`<br>`fruits/orange/177.jpg`<br>`fruits/orange/178.jpg`<br>`fruits/orange/196.jpg`<br>`fruits/orange/207.jpg`<br>`fruits/orange/244.jpg`<br>`fruits/orange/247.jpg`<br>`fruits/orange/254.jpg`<br>`fruits/orange/270.jpg`<br>`fruits/orange/76.jpg`<br>`fruits/orange/95.jpg` | 91 | exact、near | `fruits/orange/12.jpg` ↔ `fruits/orange/137.jpg`：第一档，镜像，corr 0.923、nmad 6.58、重叠 a/b 0.845/0.969、内点/匹配点 47/52<br>`fruits/orange/12.jpg` ↔ `fruits/orange/138.jpg`：第一档，镜像，corr 0.914、nmad 6.54、重叠 a/b 0.800/0.970、内点/匹配点 46/55<br>`fruits/orange/12.jpg` ↔ `fruits/orange/254.jpg`：第二档，正向，corr 0.875、nmad 12.20、重叠 a/b 0.823/1.091、内点/匹配点 19/28<br>`fruits/orange/137.jpg` ↔ `fruits/orange/138.jpg`：第一档，正向，corr 0.990、nmad 3.28、重叠 a/b 0.933/0.981、内点/匹配点 87/93<br>`fruits/orange/137.jpg` ↔ `fruits/orange/254.jpg`：第二档，镜像，corr 0.805、nmad 13.41、重叠 a/b 0.913/1.029、内点/匹配点 11/20<br>`fruits/orange/138.jpg` ↔ `fruits/orange/254.jpg`：第二档，镜像，corr 0.831、nmad 11.33、重叠 a/b 0.914/0.988、内点/匹配点 9/16 | 0 |
| `fruits/orange/120.jpg` | `fruits/orange/198.jpg`<br>`fruits/orange/248.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/121.jpg` | `fruits/orange/199.jpg`<br>`fruits/orange/250.jpg` | 3 | exact、near | `fruits/orange/121.jpg` ↔ `fruits/orange/199.jpg`：第一档，正向，corr 0.989、nmad 4.80、重叠 a/b 0.993/1.006、内点/匹配点 110/112 | 0 |
| `fruits/orange/122.jpg` | `fruits/orange/15.jpg`<br>`fruits/orange/251.jpg`<br>`fruits/orange/263.jpg`<br>`fruits/orange/52.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/123.jpg` | `fruits/orange/17.jpg`<br>`fruits/orange/232.jpg`<br>`fruits/orange/259.jpg`<br>`fruits/orange/51.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/124.jpg` | `fruits/orange/229.jpg`<br>`fruits/orange/246.jpg`<br>`fruits/orange/257.jpg`<br>`fruits/orange/48.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/orange/125.jpg` | `fruits/orange/13.jpg`<br>`fruits/orange/201.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/128.jpg` | `fruits/orange/147.jpg`<br>`fruits/orange/168.jpg`<br>`fruits/orange/2.jpg`<br>`fruits/orange/37.jpg`<br>`fruits/orange/4.jpg`<br>`fruits/orange/41.jpg`<br>`fruits/orange/65.jpg`<br>`fruits/orange/66.jpg`<br>`fruits/orange/81.jpg` | 45 | exact、near | `fruits/orange/128.jpg` ↔ `fruits/orange/147.jpg`：第一档，正向，corr 0.933、nmad 6.48、重叠 a/b 0.984/0.936、内点/匹配点 66/81 | 0 |
| `fruits/orange/130.jpg` | `fruits/orange/135.jpg`<br>`fruits/orange/179.jpg`<br>`fruits/orange/195.jpg`<br>`fruits/orange/236.jpg`<br>`fruits/orange/90.jpg`<br>`fruits/orange/99.jpg` | 21 | exact | 字节级相同 | 0 |
| `fruits/orange/131.jpg` | `fruits/orange/238.jpg`<br>`fruits/orange/63.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/132.jpg` | `fruits/orange/191.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/133.jpg` | `fruits/orange/156.jpg`<br>`fruits/orange/166.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/134.jpg` | `fruits/orange/187.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/139.jpg` | `fruits/orange/64.jpg`<br>`fruits/orange/68.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/14.jpg` | `fruits/orange/233.jpg`<br>`fruits/orange/260.jpg`<br>`fruits/orange/87.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/145.jpg` | `fruits/orange/265.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/146.jpg` | `fruits/orange/46.jpg`<br>`fruits/orange/80.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/148.jpg` | `fruits/orange/34.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/151.jpg` | `fruits/orange/216.jpg`<br>`fruits/orange/227.jpg`<br>`fruits/orange/27.jpg`<br>`fruits/orange/56.jpg`<br>`fruits/orange/9.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/orange/155.jpg` | `fruits/orange/33.jpg`<br>`fruits/orange/59.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/157.jpg` | `fruits/orange/165.jpg`<br>`fruits/orange/275.jpg`<br>`fruits/orange/75.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/158.jpg` | `fruits/orange/164.jpg`<br>`fruits/orange/21.jpg`<br>`fruits/orange/274.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/159.jpg` | `fruits/orange/16.jpg`<br>`fruits/orange/20.jpg`<br>`fruits/orange/200.jpg`<br>`fruits/orange/203.jpg`<br>`fruits/orange/249.jpg`<br>`fruits/orange/255.jpg` | 21 | exact、near | `fruits/orange/159.jpg` ↔ `fruits/orange/16.jpg`：第一档，正向，corr 0.969、nmad 2.76、重叠 a/b 0.923/0.989、内点/匹配点 52/57 | 0 |
| `fruits/orange/160.jpg` | `fruits/orange/175.jpg`<br>`fruits/orange/19.jpg`<br>`fruits/orange/256.jpg`<br>`fruits/orange/272.jpg`<br>`fruits/orange/72.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/orange/162.jpg` | `fruits/orange/202.jpg`<br>`fruits/orange/271.jpg`<br>`fruits/orange/74.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/163.jpg` | `fruits/orange/174.jpg`<br>`fruits/orange/194.jpg`<br>`fruits/orange/205.jpg`<br>`fruits/orange/241.jpg`<br>`fruits/orange/92.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/orange/18.jpg` | `fruits/orange/73.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/180.jpg` | `fruits/orange/212.jpg`<br>`fruits/orange/268.jpg`<br>`fruits/orange/32.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/181.jpg` | `fruits/orange/182.jpg`<br>`fruits/orange/30.jpg` | 3 | exact、near | `fruits/orange/181.jpg` ↔ `fruits/orange/182.jpg`：第一档，正向，corr 0.997、nmad 2.80、重叠 a/b 0.987/0.833、内点/匹配点 198/200 | 0 |
| `fruits/orange/183.jpg` | `fruits/orange/213.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/185.jpg` | `fruits/orange/35.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/193.jpg` | `fruits/orange/204.jpg`<br>`fruits/orange/239.jpg`<br>`fruits/orange/242.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/orange/197.jpg` | `fruits/orange/243.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/211.jpg` | `fruits/orange/269.jpg`<br>`fruits/orange/31.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/215.jpg` | `fruits/orange/29.jpg`<br>`fruits/orange/58.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/22.jpg` | `fruits/orange/77.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/225.jpg` | `fruits/orange/42.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/230.jpg` | `fruits/orange/258.jpg`<br>`fruits/orange/49.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/245.jpg` | `fruits/orange/94.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/252.jpg` | `fruits/orange/262.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/orange/261.jpg` | `fruits/orange/53.jpg`<br>`fruits/orange/89.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/orange/3.jpg` | `fruits/orange/39.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/0.jpg` | `fruits/pear/174.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/1.jpg` | `fruits/pear/136.jpg`<br>`fruits/pear/148.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/10.jpg` | `fruits/pear/102.jpg`<br>`fruits/pear/16.jpg`<br>`fruits/pear/64.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/100.jpg` | `fruits/pear/109.jpg`<br>`fruits/pear/143.jpg`<br>`fruits/pear/29.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/101.jpg` | `fruits/pear/119.jpg`<br>`fruits/pear/129.jpg`<br>`fruits/pear/219.jpg`<br>`fruits/pear/23.jpg`<br>`fruits/pear/26.jpg`<br>`fruits/pear/74.jpg`<br>`fruits/pear/90.jpg` | 28 | exact | 字节级相同 | 0 |
| `fruits/pear/103.jpg` | `fruits/pear/12.jpg`<br>`fruits/pear/121.jpg`<br>`fruits/pear/60.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/104.jpg` | `fruits/pear/111.jpg`<br>`fruits/pear/115.jpg`<br>`fruits/pear/189.jpg`<br>`fruits/pear/82.jpg`<br>`fruits/pear/97.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/105.jpg` | `fruits/pear/118.jpg`<br>`fruits/pear/120.jpg`<br>`fruits/pear/6.jpg`<br>`fruits/pear/62.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/pear/106.jpg` | `fruits/pear/95.jpg`<br>`fruits/pear/99.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/107.jpg` | `fruits/pear/13.jpg`<br>`fruits/pear/63.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/108.jpg` | `fruits/pear/250.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/110.jpg` | `fruits/pear/141.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/112.jpg` | `fruits/pear/138.jpg`<br>`fruits/pear/191.jpg`<br>`fruits/pear/20.jpg`<br>`fruits/pear/212.jpg`<br>`fruits/pear/249.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/113.jpg` | `fruits/pear/140.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/114.jpg` | `fruits/pear/131.jpg`<br>`fruits/pear/187.jpg`<br>`fruits/pear/218.jpg`<br>`fruits/pear/91.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/pear/116.jpg` | `fruits/pear/126.jpg`<br>`fruits/pear/214.jpg`<br>`fruits/pear/72.jpg`<br>`fruits/pear/78.jpg`<br>`fruits/pear/96.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/117.jpg` | `fruits/pear/128.jpg`<br>`fruits/pear/139.jpg`<br>`fruits/pear/18.jpg`<br>`fruits/pear/186.jpg`<br>`fruits/pear/211.jpg`<br>`fruits/pear/246.jpg`<br>`fruits/pear/75.jpg`<br>`fruits/pear/83.jpg`<br>`fruits/pear/92.jpg`<br>`fruits/pear/98.jpg` | 55 | exact | 字节级相同 | 0 |
| `fruits/pear/122.jpg` | `fruits/pear/17.jpg`<br>`fruits/pear/251.jpg`<br>`fruits/pear/61.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/124.jpg` | `fruits/pear/133.jpg`<br>`fruits/pear/144.jpg`<br>`fruits/pear/157.jpg`<br>`fruits/pear/179.jpg`<br>`fruits/pear/190.jpg`<br>`fruits/pear/216.jpg`<br>`fruits/pear/24.jpg`<br>`fruits/pear/244.jpg`<br>`fruits/pear/59.jpg`<br>`fruits/pear/81.jpg` | 55 | exact、near | `fruits/pear/124.jpg` ↔ `fruits/pear/133.jpg`：第一档，正向，corr 0.982、nmad 3.61、重叠 a/b 0.520/0.960、内点/匹配点 14/19 | 0 |
| `fruits/pear/127.jpg` | `fruits/pear/217.jpg`<br>`fruits/pear/80.jpg`<br>`fruits/pear/94.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/130.jpg` | `fruits/pear/210.jpg`<br>`fruits/pear/76.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/132.jpg` | `fruits/pear/147.jpg`<br>`fruits/pear/160.jpg`<br>`fruits/pear/178.jpg`<br>`fruits/pear/242.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/pear/134.jpg` | `fruits/pear/161.jpg`<br>`fruits/pear/220.jpg`<br>`fruits/pear/243.jpg`<br>`fruits/pear/25.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/pear/135.jpg` | `fruits/pear/149.jpg`<br>`fruits/pear/159.jpg`<br>`fruits/pear/175.jpg`<br>`fruits/pear/2.jpg`<br>`fruits/pear/54.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/137.jpg` | `fruits/pear/156.jpg`<br>`fruits/pear/240.jpg`<br>`fruits/pear/28.jpg`<br>`fruits/pear/5.jpg`<br>`fruits/pear/56.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/142.jpg` | `fruits/pear/215.jpg`<br>`fruits/pear/247.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/145.jpg` | `fruits/pear/21.jpg`<br>`fruits/pear/241.jpg`<br>`fruits/pear/27.jpg`<br>`fruits/pear/57.jpg`<br>`fruits/pear/77.jpg` | 15 | exact | 字节级相同 | 0 |
| `fruits/pear/146.jpg` | `fruits/pear/55.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/15.jpg` | `fruits/pear/65.jpg`<br>`fruits/pear/8.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/150.jpg` | `fruits/pear/70.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/152.jpg` | `fruits/pear/50.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/153.jpg` | `fruits/pear/206.jpg`<br>`fruits/pear/51.jpg`<br>`fruits/pear/66.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/155.jpg` | `fruits/pear/208.jpg`<br>`fruits/pear/35.jpg`<br>`fruits/pear/49.jpg`<br>`fruits/pear/68.jpg` | 10 | exact | 字节级相同 | 0 |
| `fruits/pear/163.jpg` | `fruits/pear/203.jpg`<br>`fruits/pear/87.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/164.jpg` | `fruits/pear/234.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/165.jpg` | `fruits/pear/231.jpg`<br>`fruits/pear/238.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/166.jpg` | `fruits/pear/200.jpg`<br>`fruits/pear/84.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/167.jpg` | `fruits/pear/185.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/168.jpg` | `fruits/pear/194.jpg`<br>`fruits/pear/233.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/170.jpg` | `fruits/pear/197.jpg`<br>`fruits/pear/198.jpg`<br>`fruits/pear/236.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/171.jpg` | `fruits/pear/193.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/172.jpg` | `fruits/pear/195.jpg`<br>`fruits/pear/232.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/173.jpg` | `fruits/pear/230.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/176.jpg` | `fruits/pear/4.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/188.jpg` | `fruits/pear/213.jpg`<br>`fruits/pear/79.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/192.jpg` | `fruits/pear/229.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/196.jpg` | `fruits/pear/222.jpg`<br>`fruits/pear/235.jpg`<br>`fruits/pear/88.jpg` | 6 | exact | 字节级相同 | 0 |
| `fruits/pear/199.jpg` | `fruits/pear/224.jpg`<br>`fruits/pear/40.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/201.jpg` | `fruits/pear/36.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/204.jpg` | `fruits/pear/32.jpg`<br>`fruits/pear/71.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/205.jpg` | `fruits/pear/34.jpg`<br>`fruits/pear/48.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/207.jpg` | `fruits/pear/53.jpg`<br>`fruits/pear/69.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/225.jpg` | `fruits/pear/239.jpg`<br>`fruits/pear/43.jpg`<br>`fruits/pear/89.jpg` | 6 | exact、near | `fruits/pear/225.jpg` ↔ `fruits/pear/89.jpg`：第一档，正向，corr 0.969、nmad 6.40、重叠 a/b 0.998/0.375、内点/匹配点 19/19 | 0 |
| `fruits/pear/226.jpg` | `fruits/pear/39.jpg`<br>`fruits/pear/42.jpg` | 3 | exact | 字节级相同 | 0 |
| `fruits/pear/228.jpg` | `fruits/pear/86.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/237.jpg` | `fruits/pear/47.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/245.jpg` | `fruits/pear/3.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/248.jpg` | `fruits/pear/7.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/33.jpg` | `fruits/pear/67.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/37.jpg` | `fruits/pear/46.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/41.jpg` | `fruits/pear/44.jpg` | 1 | exact | 字节级相同 | 0 |
| `fruits/pear/73.jpg` | `fruits/pear/93.jpg` | 1 | exact | 字节级相同 | 0 |

### 5.5 随机性控制与稳定性

- 每次估计相似变换前先 `cv2.setRNGSeed(2026)`；RANSAC 与像素核验全部在主线程按图对顺序串行执行（种子不作为参数传入，而是写进 OpenCV 的全局 / 线程状态，所以每次估计前都要重设，且不能并行），线程池只承担 `knnMatch`，不涉及随机数。
- 复核：对进入像素核验的每个图对、每个方向（共 3266 个方向），保持匹配点不变，换种子 [1, 2, 3] 各重估一次变换并重走判定。**复核 3266 对，结论变化 0 对。**
- 说明：3266 个方向在三个复核种子下的变换矩阵都与主种子逐元素相同——`estimateAffinePartial2D(method=RANSAC)` 的随机抽样不受 `cv2.setRNGSeed` 影响（内部使用固定种子的随机数发生器）。换种子重估因此等价于原样重跑，本项只说明该估计本身可重复，不能证明「换一套随机抽样序列」时结论也不变。

- **人工复核留痕（A，2026-12-26，逐对看图；只作记录，不参与判定）**：
  - 第二档的 6 个图对逐对看过，都是同一张照片的重排版 / 镜像重修版 / 内嵌同一张照片的信息图。
  - 擦边未过的 3 个图对看过，是同一批抠图素材拼成的不同构图，不是同一张图，保留：orange/101 ↔ orange/105、orange/105 ↔ orange/240、orange/192 ↔ orange/240。
  - 关键点少于 20 的 11 张唯一图逐张看过，互不重复；apple/16 与 pear/145 是同一套模板下的不同水果，分属两个类别。

## 6. 排序与命名约定

- 所有 `relpath` 相对数据根（项目目录的上一级）、正斜杠。
- 「文件名最小」= 文件名字典序最小（`10.jpg` < `2.jpg`），同名时按 relpath 升序。
- 「relpath 升序」= 字符串字典序（与 Python `sorted()` 一致）。
- 重复 / 近似重复的连通分量按 relpath 升序编号；图对在 CSV 里按 (relpath_a, relpath_b) 升序。
- 镜像对的记法：`relpath_b` 左右翻转后与 `relpath_a` 对上（即 A 对翻转后的 B 判为 `near`）。CSV 不区分方向，方向与档位见 5.4 节的证据。
