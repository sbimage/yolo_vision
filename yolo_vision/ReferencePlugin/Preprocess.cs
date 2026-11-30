using Microsoft.ML.OnnxRuntime.Tensors;
using YoloVision.Contracts;

namespace YoloVision.Onnx;

internal sealed record Transform(float Gain, int Left, int Top);
internal static class Preprocess
{
    private sealed record Filter(int Start, float[] Weights);
    private readonly record struct LinearTap(int First, int Second, int A, int B);

    private static LinearTap[] LinearAxis(int source,int target)
    {
        var taps=new LinearTap[target];
        for(int i=0;i<target;i++)
        {
            float position=(float)((i+0.5)*source/target-0.5);
            int first=(int)Math.Floor(position);
            float fraction=position-first;
            taps[i]=new(Math.Clamp(first,0,source-1),Math.Clamp(first+1,0,source-1),
                (int)Math.Round((1-fraction)*2048),(int)Math.Round(fraction*2048));
        }
        return taps;
    }

    // Match OpenCV's 8-bit INTER_LINEAR rounding used by Ultralytics letterbox.
    private static void Letterbox(ImageFrame frame,DenseTensor<float> tensor,int rw,int rh,int dx,int dy,CancellationToken token)
    {
        var xs=LinearAxis(frame.Width,rw);
        var ys=LinearAxis(frame.Height,rh);
        var rgb=frame.Rgb24.Span;
        var dst=tensor.Buffer.Span;
        int width=tensor.Dimensions[3], plane=width*tensor.Dimensions[2];
        for(int y=0;y<rh;y++)
        {
            token.ThrowIfCancellationRequested();
            var v=ys[y];
            for(int x=0;x<rw;x++)
            {
                var u=xs[x];
                for(int c=0;c<3;c++)
                {
                    int first=u.First*3+c,second=u.Second*3+c;
                    int row0=v.First*frame.Stride,row1=v.Second*frame.Stride;
                    int a=rgb[row0+first]*u.A+rgb[row0+second]*u.B;
                    int b=rgb[row1+first]*u.A+rgb[row1+second]*u.B;
                    int pixel=((((a>>4)*v.A)>>16)+(((b>>4)*v.B)>>16)+2)>>2;
                    dst[c*plane+(y+dy)*width+x+dx]=pixel/255f;
                }
            }
        }
    }

    // PIL-style triangle antialiasing for classification.
    private static Filter[] Axis(int source, int resized, int count, int offset)
    {
        var filters = new Filter[count];
        double scale = (double)source / resized;
        double radius = Math.Max(1, scale);
        for (int i = 0; i < count; i++)
        {
            double center = (offset + i + 0.5) * scale - 0.5;
            int start = Math.Max(0, (int)Math.Ceiling(center - radius));
            int end = Math.Min(source - 1, (int)Math.Floor(center + radius));
            var w = new float[end - start + 1];
            for (int j = 0; j < w.Length; j++)
                w[j] = (float)Math.Max(0, 1 - Math.Abs(start + j - center) / radius);
            float sum = w.Sum();
            for (int j = 0; j < w.Length; j++) w[j] /= sum;
            filters[i] = new(start, w);
        }
        return filters;
    }

    internal static (DenseTensor<float> Tensor, Transform Mapping) Run(ImageFrame frame, int width, int height, bool classify, CancellationToken token)
    {
        int w = frame.Width, h = frame.Height;
        if (w <= 0 || h <= 0 || frame.Stride < checked(w * 3) || frame.Rgb24.Length < checked(frame.Stride * h))
            throw new ArgumentException("RGB24 图像尺寸或行跨度无效。");
        double gain = classify ? Math.Max((double)width / w, (double)height / h) : Math.Min((double)width / w, (double)height / h);
        int rw = Math.Max(1, (int)(classify ? Math.Floor(w * gain + 1e-8) : Math.Round(w * gain)));
        int rh = Math.Max(1, (int)(classify ? Math.Floor(h * gain + 1e-8) : Math.Round(h * gain)));
        int dx = classify ? 0 : (width - rw) / 2, dy = classify ? 0 : (height - rh) / 2;
        int cols = Math.Min(width, rw), rows = Math.Min(height, rh);
        var tensor = new DenseTensor<float>(new[] { 1, 3, height, width });
        var dst = tensor.Buffer.Span;
        dst.Fill(114f / 255);
        if(!classify)
        {
            Letterbox(frame,tensor,rw,rh,dx,dy,token);
            return (tensor,new((float)gain,dx,dy));
        }
        var xs = Axis(w,rw,cols,(int)Math.Round((rw-width)/2d));
        var ys = Axis(h,rh,rows,(int)Math.Round((rh-height)/2d));
        var src = frame.Rgb24.Span;
        int plane = width * height;
        for (int y = 0; y < rows; y++)
        {
            token.ThrowIfCancellationRequested();
            var fy = ys[y];
            for (int x = 0; x < cols; x++)
            {
                var fx = xs[x];
                for (int c = 0; c < 3; c++)
                {
                    float value = 0;
                    for (int j = 0; j < fy.Weights.Length; j++)
                    {
                        int start = (fy.Start + j) * frame.Stride + fx.Start * 3 + c;
                        float row = 0;
                        for (int k = 0; k < fx.Weights.Length; k++) row += src[start + 3 * k] * fx.Weights[k];
                        value += MathF.Floor(row + 0.5f) * fy.Weights[j];
                    }
                    dst[c * plane + (y + dy) * width + x + dx] = MathF.Floor(value + 0.5f) / 255;
                }
            }
        }
        return (tensor, new((float)gain, dx, dy));
    }
}
