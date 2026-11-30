using System.Diagnostics;
using System.Drawing;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using YoloVision.Contracts;

namespace YoloVision.Onnx;

public sealed class YoloPlugin : IYoloPlugin
{
    public IYoloSession Open(ModelSpec model, string packageDirectory) => new Session(model, packageDirectory);
}

internal sealed class Session : IYoloSession
{
    private readonly InferenceSession runtime;
    private readonly ModelSpec model;
    private readonly string[] labels;
    private readonly string input;
    private readonly int width, height;

    public Session(ModelSpec model, string directory)
    {
        this.model = model;
        string decoder = model.Task switch {
            YoloTask.Classification => "v8-classify", YoloTask.Detection => "v8-detect",
            YoloTask.InstanceSegmentation => "v8-segment", _ => throw new NotSupportedException(model.Task.ToString())
        };
        if (model.Decoder != decoder) throw new InvalidDataException($"解码器应为 {decoder}。");
        if (string.IsNullOrWhiteSpace(model.Labels)) throw new InvalidDataException("参考插件需要 labels 类别表。");
        labels = JsonSerializer.Deserialize<string[]>(File.ReadAllText(Path.Combine(directory, model.Labels))) ?? [];
        if (labels.Length == 0 || labels.Any(string.IsNullOrWhiteSpace)) throw new InvalidDataException("类别表为空或无效。");
        using var options = new SessionOptions { IntraOpNumThreads = Math.Min(4, Environment.ProcessorCount) };
        runtime = new(Path.Combine(directory, model.Weights), options);
        try
        {
            var node = runtime.InputMetadata.Single();
            input = node.Key;
            if (node.Value.ElementType != typeof(float) || node.Value.Dimensions is not [1, 3, > 0, > 0])
                throw new InvalidDataException("需要固定尺寸 FP32 NCHW 输入。");
            height = node.Value.Dimensions[2]; width = node.Value.Dimensions[3];
            var outputs = runtime.OutputMetadata;
            bool valid = outputs.Values.All(n => n.ElementType == typeof(float));
            int[] shape = outputs.TryGetValue("output0", out var output) ? output.Dimensions : [];
            valid &= model.Task switch {
                YoloTask.Classification => width == height && outputs.Count == 1 && shape.SequenceEqual(new[] { 1, labels.Length }),
                YoloTask.Detection => outputs.Count == 1 && shape is [1, _, > 0] && shape[1] == labels.Length + 4,
                _ => outputs.Count == 2 && outputs.TryGetValue("output1", out var proto) && proto.Dimensions is [1, > 0, > 0, > 0]
                     && shape is [1, _, > 0] && shape[1] == 4 + labels.Length + proto.Dimensions[1]
            };
            if (!valid) throw new InvalidDataException($"输出形状、类别数或输出名称与 {decoder} 不匹配。");
        }
        catch { runtime.Dispose(); throw; }
    }

    public ValueTask<YoloResult> PredictAsync(ImageFrame frame, PredictionOptions options, CancellationToken token)
    {
        var clock = Stopwatch.StartNew();
        bool classify = model.Task == YoloTask.Classification;
        var (tensor, mapping) = Preprocess.Run(frame, width, height, classify, token);
        using var run = new RunOptions();
        using var registration = token.Register(() => run.Terminate = true);
        try
        {
            using var outputs = runtime.Run(new[] { NamedOnnxValue.CreateFromTensor(input, tensor) }, runtime.OutputMetadata.Keys.ToArray(), run);
            var head = outputs.Single(o => o.Name == "output0").AsTensor<float>();
            ResultInfo Info() => new(model.Id, frame.Width, frame.Height, clock.Elapsed);
            if (classify)
            {
                var scores = labels.Select((label,i) => new ClassScore(i,label,head[0,i])).OrderByDescending(c => c.Score).ToArray();
                return ValueTask.FromResult<YoloResult>(new ClassificationResult(Info(), scores));
            }
            var kept = Decode(head, frame, mapping, options, token);
            if (model.Task == YoloTask.Detection)
                return ValueTask.FromResult<YoloResult>(new DetectionResult(Info(), kept.Select(k => k.Object).ToArray()));
            var proto = outputs.Single(o => o.Name == "output1").AsTensor<float>();
            var instances = new List<Segment>();
            foreach (var (obj, index, _) in kept)
            {
                var mask = MaskDecoder.Decode(proto, head, index, labels.Length + 4, frame, obj.Bounds, token);
                if (mask.Pixels.Span.Contains((byte)1)) instances.Add(new(obj, mask));
            }
            return ValueTask.FromResult<YoloResult>(new InstanceSegmentationResult(Info(), instances));
        }
        catch (OnnxRuntimeException) when (token.IsCancellationRequested) { throw new OperationCanceledException(token); }
    }

    private sealed record Candidate(Detection Object, int Index, RectangleF Raw);
    private List<Candidate> Decode(Tensor<float> head, ImageFrame image, Transform t, PredictionOptions options, CancellationToken token)
    {
        var all = new List<Candidate>();
        for (int i = 0; i < head.Dimensions[2]; i++)
        {
            int best = 0;
            for (int c = 1; c < labels.Length; c++) if (head[0,4+c,i] > head[0,4+best,i]) best = c;
            float score = head[0,4+best,i];
            if (!(score > options.Confidence)) continue;
            float w = head[0,2,i], h = head[0,3,i];
            var raw = new RectangleF(head[0,0,i] - w/2, head[0,1,i] - h/2, w, h);
            float X(float x) => Math.Clamp((x - t.Left) / t.Gain, 0, image.Width);
            float Y(float y) => Math.Clamp((y - t.Top) / t.Gain, 0, image.Height);
            var bounds = RectangleF.FromLTRB(X(raw.Left),Y(raw.Top),X(raw.Right),Y(raw.Bottom));
            if (bounds.Width > 0 && bounds.Height > 0) all.Add(new(new(new(best,labels[best],score),bounds),i,raw));
        }
        var kept = new List<Candidate>();
        foreach (var candidate in all.OrderByDescending(c => c.Object.Class.Score))
        {
            token.ThrowIfCancellationRequested();
            if (kept.Any(k => k.Object.Class.Id == candidate.Object.Class.Id && IoU(k.Raw,candidate.Raw) > options.Iou)) continue;
            kept.Add(candidate);
            if (kept.Count == 300) break;
        }
        return kept;
    }
    private static float IoU(RectangleF a, RectangleF b)
    {
        var part = RectangleF.Intersect(a,b);
        float intersection = part.Width * part.Height;
        return intersection / (a.Width*a.Height + b.Width*b.Height - intersection);
    }
    public void Dispose() => runtime.Dispose();
}
