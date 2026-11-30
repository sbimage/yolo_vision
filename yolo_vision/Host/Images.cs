using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using YoloVision.Contracts;

namespace yolo_vision;

internal static class Images
{
    public static ImageFrame Read(Bitmap bitmap)
    {
        int width = bitmap.Width, height = bitmap.Height;
        var bounds = new Rectangle(0,0,width,height);
        var locked = bitmap.LockBits(bounds,ImageLockMode.ReadOnly,PixelFormat.Format24bppRgb);
        try
        {
            int stride = checked(width*3);
            var rgb = new byte[checked(stride*height)];
            for (int y=0; y<height; y++)
            {
                int row = y*stride;
                Marshal.Copy(locked.Scan0+y*locked.Stride,rgb,row,stride);
                for (int x=row; x<row+stride; x+=3) (rgb[x],rgb[x+2]) = (rgb[x+2],rgb[x]);
            }
            return new(width,height,stride,rgb);
        }
        finally { bitmap.UnlockBits(locked); }
    }

    public static Bitmap Overlay(int width, int height, Func<int,int> color)
    {
        var bitmap = new Bitmap(width,height,PixelFormat.Format32bppArgb);
        var locked = bitmap.LockBits(new(0,0,width,height),ImageLockMode.WriteOnly,PixelFormat.Format32bppArgb);
        try
        {
            var row = new int[width];
            for (int y=0; y<height; y++)
            {
                for (int x=0; x<width; x++) row[x] = color(y*width+x);
                Marshal.Copy(row,0,locked.Scan0+y*locked.Stride,width);
            }
        }
        finally { bitmap.UnlockBits(locked); }
        return bitmap;
    }
}
