using YoloVision.Contracts;

namespace yolo_vision;

internal static class DisplaySamples
{
    public static readonly string[] Names=["姿态关键点","旋转框","语义分割","深度图"];
    public static (Bitmap Image,YoloResult Result) Create(int kind)
    {
        const int w=384,h=256;
        var bitmap=new Bitmap(w,h);
        using(var g=Graphics.FromImage(bitmap))
        {
            g.Clear(Color.FromArgb(49,57,65));
            using var plate=new SolidBrush(Color.FromArgb(157,166,172));
            g.FillRectangle(plate,80,80,224,96);
            g.FillEllipse(Brushes.DimGray,108,112,32,32);
            g.FillEllipse(Brushes.DimGray,244,112,32,32);
        }
        var info=new ResultInfo("display-sample",w,h,TimeSpan.Zero);
        var part=new Detection(new(1,"定位板",1),new(80,80,224,96));
        bool Plate(int i) => i%w is >=80 and <304 && i/w is >=80 and <176;
        YoloResult result=kind switch {
            0 => new PoseResult(info,new(["左孔","右孔"],[(0,1)]),[new(part,[new(new(124,128),1),new(new(260,128),1)])]),
            1 => new OrientedDetectionResult(info,[new(part.Class,[new(80,80),new(304,80),new(304,176),new(80,176)])]),
            2 => new SemanticSegmentationResult(info,Enumerable.Range(0,w*h).Select(i=>Plate(i)?1:0).ToArray(),new Dictionary<int,string>{{0,"背景"},{1,"定位板"}}),
            _ => new DepthResult(info,Enumerable.Range(0,w*h).Select(i=>Plate(i)?12f+i%w/100f:20f).ToArray(),"mm")
        };
        return (bitmap,result);
    }
}
