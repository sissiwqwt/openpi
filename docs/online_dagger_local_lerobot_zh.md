# Online DAgger 本地 LeRobot 支持说明

作者：zimo wen

本文档说明了在 `rdp_openpi` 现有 online DAgger 流程上新增的“本地 LeRobot 在线数据接入”能力。

## 背景

在这次改动之前，这个分支中的 online DAgger 只支持从 datacloud 服务拉取新数据：

1. 通过 `/v1/logs` 查询新的录制记录
2. 通过 `/v1/download_records` 下载原始记录
3. 将原始记录转换成 episode 数组
4. 将新 episode 追加到在线数据集

这条路径仍然保留。

本次改动新增了第二种在线数据来源：

- 扫描本地目录
- 将该目录下的每个一级子目录视为一个 LeRobot 数据集来源
- 直接从这些本地 LeRobot 数据集中读取 episode
- 将读出的 episode 追加到 online DAgger 使用的同一个在线数据集中

## 改动内容

核心变化是 `OnlineDataFetcher` 现在支持两类输入源：

- datacloud 录制数据
- 本地 LeRobot 数据集

新的本地数据源由 `local_lerobot_data_root` 控制。

如果设置了这个字段，那么 `fetch_new_episodes()` 在执行时，除了处理云端数据之外，还会扫描这个本地目录并加载新发现的 LeRobot 数据集。

## 修改文件

- `src/openpi/training/online_data_fetcher.py`
  增加了本地目录扫描、本地 LeRobot 加载，以及懒加载导入逻辑，使得 local-only 模式不再依赖云端转换路径的额外依赖。
- `src/openpi/training/config.py`
  在 `OnlineDaggerTrainConfig` 中新增了 `local_lerobot_data_root`。
- `scripts/train_online_dagger.py`
  将新的配置字段接入 `OnlineDataFetcher`。
- `scripts/train_online_dagger.sh`
  增加了 `LOCAL_LEROBOT_DATA_ROOT` 示例参数。
- `src/openpi/training/online_data_fetcher_test.py`
  新增了一个聚焦测试，验证本地 LeRobot 数据集的发现与追加行为。

## 当前架构

训练侧架构现在如下：

```text
train_online_dagger.py
    -> OnlineDataFetcher
        -> datacloud 路径
        -> 本地 LeRobot 路径
    -> HybridDataset
        -> offline dataset
        -> online dataset
    -> HybridDataLoader
    -> train loop
```

在线数据集本身仍然是 `HybridDataset` 创建的 LeRobot 数据集。变化点只在于：在写入这个在线数据集之前，新的 episode 现在可以来自云端，也可以来自本地 LeRobot 数据集。

## 数据流

### 1. 训练循环

`scripts/train_online_dagger.py` 会在每个 `fetch_interval` 调用：

```python
new_episodes = data_fetcher.fetch_new_episodes()
```

如果发现了新的 episode，就继续调用：

```python
hybrid_dataset.append_episodes(new_episodes, task=online_config.task_description)
```

### 2. Fetcher 分发逻辑

`fetch_new_episodes()` 现在会做两件事：

1. 调用 `_fetch_new_cloud_episodes()`
2. 调用 `_fetch_new_local_episodes()`

然后把两边拿到的 episode 合并成同一个列表返回。

### 3. 本地 LeRobot 扫描

`_fetch_new_local_episodes()` 会扫描：

```text
local_lerobot_data_root/
    dataset_a/
    dataset_b/
    dataset_c/
```

只会考虑一级子目录。当前实现会检查子目录下是否存在：

- `meta/`
- `data/`

如果同时存在，就认为这个子目录看起来像一个 LeRobot 数据集。

### 4. 一个目录对应一个数据集来源

每个匹配到的子目录都会通过下面这种方式加载：

```python
LeRobotDataset(dataset_root.name, root=dataset_root)
```

这意味着每个本地子目录都会被当成一个独立的 LeRobot 数据集根目录。

### 5. Episode 提取

加载器会遍历这个 LeRobot 数据集中的所有 frame，并按 `episode_index` 分组。

对每个 episode，会构建：

- 按时间堆叠后的特征数组，例如 `state`、`actions`，以及存在时的图像特征
- `task`

最终输出格式与现有 `HybridDataset.append_episodes()` 期望的输入一致：

```python
list[dict[str, np.ndarray]]
```

### 6. 追加到在线数据集

在构建出 episode 列表之后，仍然复用原有的追加逻辑，不改变现有训练链路：

- `HybridDataset.append_episodes()` 将 frame 写入在线 LeRobot 数据集
- 在线元数据被刷新
- 后续 batch 可以同时从 offline 和 online 数据中采样

## 当前已完成的功能

目前已经完成并落地的能力包括：

- 保留原有 datacloud 在线拉数路径
- 新增 local-only 模式
- 支持 cloud + local 同时开启
- 本地目录按一级子目录发现 LeRobot 数据集
- 自动跳过当前训练进程内已经处理过的本地数据集
- 将本地 LeRobot 数据直接转成 `HybridDataset.append_episodes()` 可接收的 episode 列表
- 继续复用原有在线数据集追加、采样和训练逻辑
- 通过懒加载导入，避免 local-only 模式强依赖 `lz4`、`bson` 和云端转换工具

## 当前行为与限制

### 已支持行为

- 仅云端模式可用
- 仅本地模式可用
- 云端和本地同时启用可用
- 已经处理过的本地数据集在后续轮询中会被跳过

### 当前本地扫描规则

- 只扫描一级子目录
- 每个数据集在单个训练进程内只导入一次
- 子目录必须包含 `meta/` 和 `data/`
- 实际读取的 feature key 仅限于在线配置请求的特征，或者默认特征集合中同时在数据集中存在的键

### 为什么要加懒加载导入

原始实现会在模块导入阶段就引入云端数据转换依赖。

这会导致 local-only 模式即使根本不需要云端转换路径，也仍然会因为缺少下列依赖而失败：

- `lz4`
- `bson`
- 原始记录转换工具

更新后的实现将这些导入移动到了云端转换路径内部，因此本地 LeRobot 接入可以独立运行。

## 配置方式

新增配置字段为：

```python
local_lerobot_data_root: str = ""
```

命令行示例：

```bash
python scripts/train_online_dagger.py \
  --config-name=... \
  --exp-name=... \
  --online-repo-id=... \
  --local-lerobot-data-root=/path/to/local_lerobot_root
```

目录结构示例：

```text
/path/to/local_lerobot_root/
    episode_a/
        meta/
        data/
    episode_b/
        meta/
        data/
```

其中 `episode_a` 和 `episode_b` 都需要是完整的 LeRobot 数据集目录。

## 如何测试

新增测试文件：

- `src/openpi/training/online_data_fetcher_test.py`

这个测试会验证：

1. 可以从父目录下发现两个临时本地 LeRobot 数据集
2. 这两个数据集可以被转换成 episode 列表
3. 这些 episode 可以被追加进 `HybridDataset`
4. 重复调用抓取接口时，不会重复导入同一个本地数据集
5. 在 local-only 模式下，不会触发 datacloud 请求路径

建议优先执行的聚焦测试命令：

```bash
uv run pytest src/openpi/training/online_data_fetcher_test.py -q
```

额外的回归命令：

```bash
uv run pytest src/openpi/training/online_data_fetcher_test.py src/openpi/training/data_loader_test.py -k 'not test_with_real_dataset' -q
```

`test_with_real_dataset` 被排除，是因为它依赖外部数据集下载能力，和这次本地 LeRobot 数据接入改动无关。

### 手工联调验证

如果你想验证“训练脚本是否真的能在轮询时吃到本地 LeRobot 数据”，可以这样做：

1. 准备一个离线数据集 `offline_repo_id`
2. 准备一个本地目录，例如 `/path/to/local_lerobot_root/`
3. 在该目录下放入若干完整的 LeRobot 子目录，每个子目录都包含 `meta/` 和 `data/`
4. 启动训练时传入：

```bash
python scripts/train_online_dagger.py \
  --config-name=... \
  --exp-name=... \
  --online-repo-id=... \
  --local-lerobot-data-root=/path/to/local_lerobot_root \
  --identifier='' \
  --datacloud-endpoint=''
```

验证点如下：

- 日志中应出现本地 LeRobot 数据集被加载的记录
- `HybridDataset.append_episodes()` 会把新 episode 写入在线数据集
- 后续训练 step 可以从 online dataset 采样
- 如果再次轮询且目录内容未变化，已经处理过的子目录不会被重复导入

## 总结

online DAgger 的整体训练架构没有变化。

真正变化的是在线 episode 的来源：

- 之前：只能来自 datacloud
- 现在：可以来自 datacloud，或者本地 LeRobot 数据集，或者两者同时使用

追加、采样和训练仍然走原有链路，因此这次修改的入侵性较小，也更符合现有代码结构。
