using System.Drawing;
using System.Text.Json.Serialization;

namespace YoloVision.Contracts;

public enum YoloTask { Detection, InstanceSegmentation, Classification, Pose, OrientedDetection, SemanticSegmentation, Depth }

// Row-major RGB24, top row first. The input buffer is borrowed until PredictAsync completes.
public sealed record ImageFrame(int Width, int Height, int Stride, ReadOnlyMemory<byte> Rgb24);
public sealed record ModelSpec(string Id, string Name, [property: JsonRequired] YoloTask Task, string Weights, string? Labels, string Decoder);
public sealed record PredictionOptions(float Confidence = 0.25f, float Iou = 0.45f);
public interface IYoloPlugin
{
    IYoloSession Open(ModelSpec model, string packageDirectory);
}
public interface IYoloSession : IDisposable
{
    ValueTask<YoloResult> PredictAsync(ImageFrame image, PredictionOptions options, CancellationToken cancellation);
}

public sealed record ResultInfo(string ModelId, int Width, int Height, TimeSpan Elapsed);
public sealed record ClassScore(int Id, string Label, float Score);
public sealed record Detection(ClassScore Class, RectangleF Bounds);
// Pixels are owned by the result. Origin locates this tightly packed 0/1 mask on the source image.
public sealed record InstanceMask(Rectangle Region, ReadOnlyMemory<byte> Pixels);
public sealed record Segment(Detection Object, InstanceMask Mask);
public sealed record Keypoint(PointF Position, float? Confidence);
public sealed record Skeleton(IReadOnlyList<string> Names, IReadOnlyList<(int From, int To)> Edges);
public sealed record Pose(Detection Object, IReadOnlyList<Keypoint> Points);
public sealed record OrientedBox(ClassScore Class, IReadOnlyList<PointF> ClockwiseCorners);

public abstract record YoloResult(ResultInfo Info, YoloTask Task);
public sealed record DetectionResult(ResultInfo Info, IReadOnlyList<Detection> Objects) : YoloResult(Info, YoloTask.Detection);
public sealed record InstanceSegmentationResult(ResultInfo Info, IReadOnlyList<Segment> Instances) : YoloResult(Info, YoloTask.InstanceSegmentation);
public sealed record ClassificationResult(ResultInfo Info, IReadOnlyList<ClassScore> Classes) : YoloResult(Info, YoloTask.Classification);
public sealed record PoseResult(ResultInfo Info, Skeleton Skeleton, IReadOnlyList<Pose> Objects) : YoloResult(Info, YoloTask.Pose);
public sealed record OrientedDetectionResult(ResultInfo Info, IReadOnlyList<OrientedBox> Objects) : YoloResult(Info, YoloTask.OrientedDetection);
public sealed record SemanticSegmentationResult(ResultInfo Info, ReadOnlyMemory<int> ClassMap, IReadOnlyDictionary<int,string> Labels) : YoloResult(Info, YoloTask.SemanticSegmentation);
// Full-resolution row-major map. Nonfinite values represent missing depth.
public sealed record DepthResult(ResultInfo Info, ReadOnlyMemory<float> Values, string Unit) : YoloResult(Info, YoloTask.Depth);
