# YOLO Vision 视觉检测工作台

打开上一级的 `yolo_vision.sln`，以 `yolo_vision` 为启动项目按 F5。现场使用时，从发布目录启动 `yolo_vision.exe`。运行环境为 Windows x64 和 .NET 8 Desktop Runtime。三个参考模型均在本机 CPU 执行，运行工作台只需发布目录。

## 操作

启动会加载随包的 `Samples/bus.png`。选择模型，点击“运行推理”。“打开图像”支持 PNG、JPEG、BMP 和 TIFF。滚轮缩放、拖动平移、双击适应窗口。选择右侧某一行可突出对应目标并查看原图坐标。分割可调叠加透明度，分类显示前五名。下拉菜单“查看展示样例”提供四类固定数据和验收图像入口。

发布目录旁的 `Plugins` 位于 EXE 的**同一目录内**。先在其他目录准备完整算法包，再把整个包文件夹放入 `Plugins` 并点击“刷新算法”。升级或移除已使用的算法包前退出程序。重新编译开发项目时，构建会重新部署参考包；现场增删操作请在发布目录进行。“插件诊断”显示清单、缺失文件和运行错误。

## SDK 与包约定

解决方案包含 WinForms 主程序、`YoloVision.Contracts` 和 `YoloVision.Onnx`。发布目录的 `SDK` 附带接口和参考插件源码，包清单实例位于 `Plugins/Ultralytics/plugin.json`。插件与宿主共享 EXE 旁边的接口程序集。面向受信任的本机插件，每个会话在独立的程序集加载上下文运行。

1. 创建 .NET 8 类库，按参考插件项目配置 win-x64、EnableDynamicLoading 和共享接口引用。实现带公有无参构造函数的 `IYoloPlugin`；其 Open 方法创建可复用的 `IYoloSession`。通过 Dispose 释放模型和原生句柄。
2. 复制现有清单，为包填写 id、version、apiVersion（当前为 1）、assembly 和 entryType。每个模型填写全局唯一 id、显示名称 name、任务 task、入口可识别的 decoder 和相对路径 weights；有类别表时填写 labels。本参考插件用 UTF-8 JSON 字符串数组，数组下标等于类别 ID。
3. 构建类库，把入口 DLL、同名 .deps.json、托管和原生依赖、清单及模型文件放入同一包目录，保持依赖和清单中的相对路径。宿主持有唯一的 Contracts 类型。相同输入输出规格的不同权重可以在同一清单登记多次。
4. 每次 PredictAsync 接收一张由上至下、带字节行跨度的 RGB24 图像。输入缓冲区借用至本次调用结束，同一会话串行调用；插件需响应 CancellationToken。返回的结果及其数组供界面继续读取，下一次推理或释放会话不得改变它们。预处理和坐标还原由插件负责。
5. ResultInfo 填入模型 ID、原图宽高和预处理至解码完成的总用时。检测框以原图左上为原点，右、下为开边界。分数取值 0 到 1。零目标返回类型正确的空集合，失败抛出含原因的异常。主程序核验任务、ID 和尺寸，按照返回类型渲染。

| task | 结果含义 |
|---|---|
| Detection | 每个实例的类别、分数和原图矩形框 |
| InstanceSegmentation | 每个实例的检测信息和掩膜。Region 是原图整数区域，Pixels 为区域内逐行排列的 0/1 字节 |
| Classification | 整图所有类别的分数，工作台排序显示 |
| Pose | 每个实例的框和关键点；点按 Skeleton.Names 排列，Edges 使用从零开始的点索引，点置信度可空 |
| OrientedDetection | 每个实例的类别和四个顺时针原图角点 |
| SemanticSegmentation | 原图宽 × 高的行优先类别 ID 图和 ID 到标签的映射 |
| Depth | 原图宽 × 高的行优先浮点图，Unit 声明单位，非有限值表示缺测 |

## 参考模型与验收

采用 Ultralytics 8.4.36 将 YOLOv8n 的 PyTorch 权重导出成 FP32 ONNX，opset 17，batch 1，固定输入，不嵌入 NMS。CPU 引擎为 Microsoft.ML.OnnxRuntime 1.22.1。检测权重来自本机已有 yolov8n.pt（SHA-256 前缀 f59b3d83），分割与分类权重来自官方 v8.4.0 资产发布。bus.png 是已安装 Ultralytics 的 bus.jpg 解码后的无损样例，empty.png 是 500 × 300 的均匀灰图。[官方模型资产](https://github.com/ultralytics/assets/releases/tag/v8.4.0)

| 模型 | 已验收的导出规格 | bus.png 与 PyTorch 对照 |
|---|---|---|
| yolov8n | 640 × 640；output0 为 [1,84,8400]；类别内 NMS | 5 个目标，框坐标最大差小于 0.001 px |
| yolov8n-seg | 640 × 640；output0 为 [1,116,8400]，output1 为 [1,32,160,160] | 6 个实例，最低掩膜 IoU 按四位小数计为 1.0000 |
| yolov8n-cls | 224 × 224；短边缩放、居中裁剪；output0 为 [1,1000] 概率 | Top-5 顺序一致，最大分数差小于 0.0001 |

灰图检测与实例分割均返回零个目标，分类 Top-5 与参考一致。姿态、旋转框、语义分割和深度已验证固定数据绘制，当前发布包未提供这四类推理模型。其他 YOLO 版本或导出布局需选择相应解码器，并用具体权重验收。

在项目目录执行：

```powershell
dotnet publish yolo_vision.csproj -c Release -o artifacts/YoloVision
dotnet run --project Acceptance/Acceptance.csproj -c Release -- artifacts/YoloVision Samples
```

验收从发布包加载 DLL，按 `Samples/reference.json` 检查 ONNX 的完整 SHA-256、类别、框、概率和六张参考掩膜，再验证插件增删与工作台切换。阈值为框坐标最大差 3 px、检测分数差 0.025、掩膜 IoU 至少 0.97；分类要求前五名逐项相同且分数差至多 0.015。

需要重新生成对照数据时，准备 yolov8n.pt、yolov8n-seg.pt、yolov8n-cls.pt，在安装了 ultralytics 8.4.36、torch、opencv-python、onnx 的 Python 环境中执行 `python Acceptance/prepare.py 权重目录`。该命令重新生成 ReferencePlugin/models 和 Samples 中的对照文件。参考参数为 CPU、rect=False、置信度 0.25、IoU 0.45、retina_masks=True。

模型来源及第三方组件许可文本见插件包的 Notices 目录。
