using System.Drawing;
using Microsoft.ML.OnnxRuntime.Tensors;
using YoloVision.Contracts;

namespace YoloVision.Onnx;

internal static class MaskDecoder
{
    internal static InstanceMask Decode(Tensor<float> proto, Tensor<float> head, int index, int offset, ImageFrame image, RectangleF box, CancellationToken token)
    {
        int h = proto.Dimensions[2], w = proto.Dimensions[3];
        float[] logits = new float[h * w];
        for (int c = 0; c < proto.Dimensions[1]; c++)
        {
            float weight = head[0,offset+c,index];
            for (int i = 0; i < logits.Length; i++)
                logits[i] += weight * proto.GetValue(c * logits.Length + i);
        }
        double gain = Math.Min((double)w/image.Width, (double)h/image.Height);
        int rw = Math.Max(1,(int)Math.Round(image.Width*gain)), rh = Math.Max(1,(int)Math.Round(image.Height*gain));
        int left = (w-rw)/2, top = (h-rh)/2;
        var region = Rectangle.FromLTRB((int)Math.Round(box.Left),(int)Math.Round(box.Top),(int)Math.Round(box.Right),(int)Math.Round(box.Bottom));
        byte[] pixels = new byte[checked(region.Width * region.Height)];
        for (int y = 0; y < region.Height; y++)
        {
            token.ThrowIfCancellationRequested();
            float v = Math.Clamp((region.Y+y+0.5f)*rh/image.Height-0.5f,0,rh-1);
            int y0 = (int)v, y1 = Math.Min(y0+1,rh-1);
            for (int x = 0; x < region.Width; x++)
            {
                float u = Math.Clamp((region.X+x+0.5f)*rw/image.Width-0.5f,0,rw-1);
                int x0 = (int)u, x1 = Math.Min(x0+1,rw-1);
                float LerpRow(int row) => logits[(top+row)*w+left+x0]*(1-(u-x0)) + logits[(top+row)*w+left+x1]*(u-x0);
                if (LerpRow(y0)*(1-(v-y0)) + LerpRow(y1)*(v-y0) > 0) pixels[y*region.Width+x] = 1;
            }
        }
        return new(region,pixels);
    }
}
