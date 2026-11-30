using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using YoloVision.Contracts;

namespace yolo_vision;

internal sealed class InspectionCanvas : Control
{
    internal static readonly Color[] Palette = [Color.FromArgb(49,213,195),Color.FromArgb(255,181,80),Color.FromArgb(86,166,254),Color.FromArgb(236,126,168)];
    private Bitmap? photo;
    private YoloResult? result;
    private readonly List<(Bitmap Bitmap,Rectangle Region,int Index)> layers = [];
    private float zoom = 1;
    private PointF offset;
    private Point drag;
    private int selected = -1;
    public float Opacity { get; set; } = 0.5f;
    public int Selected { set { selected = value; Invalidate(); } }
    public InspectionCanvas()
    {
        DoubleBuffered = true;
        BackColor = Color.FromArgb(15,20,26);
        ResizeRedraw = true;
        MouseDown += (_,e) => { if(e.Button == MouseButtons.Left) { Focus(); Capture=true; drag=e.Location; } };
        MouseMove += (_,e) => {
            if (!Capture) return;
            offset = new(offset.X + e.X-drag.X,offset.Y + e.Y-drag.Y);
            drag=e.Location; Invalidate();
        };
        MouseUp += (_,_) => Capture=false;
        MouseDoubleClick += (_,_) => Fit();
    }
    public void Fit() { zoom=1; offset=PointF.Empty; Invalidate(); }
    public void SetImage(Bitmap? image) { photo=image; SetResult(null); Fit(); }
    private float ScaleFactor => photo == null ? 1 : Math.Max(.001f,Math.Min((Width-24f)/photo.Width,(Height-24f)/photo.Height))*zoom;
    protected override void OnMouseWheel(MouseEventArgs e)
    {
        float next = Math.Clamp(zoom*(e.Delta>0 ? 1.2f : 1/1.2f),0.25f,16);
        float ratio=next/zoom;
        offset = new(e.X-Width/2f-(e.X-Width/2f-offset.X)*ratio,e.Y-Height/2f-(e.Y-Height/2f-offset.Y)*ratio);
        zoom=next; Invalidate();
        base.OnMouseWheel(e);
    }
    public void SetResult(YoloResult? value)
    {
        foreach(var layer in layers) layer.Bitmap.Dispose();
        layers.Clear(); result=value; selected=-1;
        switch(value)
        {
            case InstanceSegmentationResult seg:
                for(int i=0; i<seg.Instances.Count; i++)
                {
                    var mask=seg.Instances[i].Mask;
                    if(mask.Region.Width <= 0 || mask.Region.Height <= 0) continue;
                    int argb=Palette[i%Palette.Length].ToArgb();
                    layers.Add((Images.Overlay(mask.Region.Width,mask.Region.Height,k => mask.Pixels.Span[k]==0 ? 0 : argb),mask.Region,i));
                }
                break;
            case SemanticSegmentationResult sem:
                AddMap(sem.Info,k => sem.ClassMap.Span[k] is int id && sem.Labels.ContainsKey(id) ? Palette[(uint)id % Palette.Length].ToArgb() : 0);
                break;
            case DepthResult depth:
                var values=depth.Values.Span;
                float min=float.PositiveInfinity,max=float.NegativeInfinity;
                foreach(float v in values) if(float.IsFinite(v)) { min=Math.Min(min,v); max=Math.Max(max,v); }
                AddMap(depth.Info,k => {
                    float v=depth.Values.Span[k];
                    if(!float.IsFinite(v)) return 0;
                    int t=(int)(255*Math.Clamp((v-min)/Math.Max(1e-6f,max-min),0,1));
                    return Color.FromArgb(t,180,255-t).ToArgb();
                });
                break;
        }
        Invalidate();
    }
    private void AddMap(ResultInfo info,Func<int,int> color) =>
        layers.Add((Images.Overlay(info.Width,info.Height,color),new(0,0,info.Width,info.Height),-1));

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        var g=e.Graphics;
        if(photo==null)
        {
            TextRenderer.DrawText(g,"打开图像开始检测",Font,ClientRectangle,Color.SlateGray,TextFormatFlags.HorizontalCenter|TextFormatFlags.VerticalCenter);
            return;
        }
        float scale=ScaleFactor;
        g.TranslateTransform((Width-photo.Width*scale)/2+offset.X,(Height-photo.Height*scale)/2+offset.Y);
        g.ScaleTransform(scale,scale);
        g.InterpolationMode=InterpolationMode.NearestNeighbor;
        g.PixelOffsetMode=PixelOffsetMode.Half;
        g.DrawImage(photo,new Rectangle(0,0,photo.Width,photo.Height));
        foreach(var layer in layers)
        {
            using var attributes=new ImageAttributes();
            float alpha=selected>=0 && layer.Index>=0 && layer.Index!=selected ? Opacity*.18f : Opacity;
            attributes.SetColorMatrix(new ColorMatrix { Matrix33=alpha });
            g.DrawImage(layer.Bitmap,layer.Region,0,0,layer.Bitmap.Width,layer.Bitmap.Height,GraphicsUnit.Pixel,attributes);
        }
        g.SmoothingMode=SmoothingMode.AntiAlias;
        Pen PenFor(int i) => new(selected==i ? Color.White : Palette[i%Palette.Length],(selected==i ? 3 : 1.6f)/scale);
        void Box(Detection d,int i)
        {
            using var pen=PenFor(i);
            g.DrawRectangle(pen,d.Bounds.X,d.Bounds.Y,d.Bounds.Width,d.Bounds.Height);
        }
        switch(result)
        {
            case DetectionResult d:
                for(int i=0;i<d.Objects.Count;i++) Box(d.Objects[i],i);
                break;
            case InstanceSegmentationResult s:
                for(int i=0;i<s.Instances.Count;i++) Box(s.Instances[i].Object,i);
                break;
            case OrientedDetectionResult o:
                for(int i=0;i<o.Objects.Count;i++) { using var pen=PenFor(i); g.DrawPolygon(pen,o.Objects[i].ClockwiseCorners.ToArray()); }
                break;
            case PoseResult p:
                for(int i=0;i<p.Objects.Count;i++)
                {
                    var pose=p.Objects[i]; Box(pose.Object,i);
                    using var pen=PenFor(i);
                    foreach(var (a,b) in p.Skeleton.Edges)
                        if(pose.Points[a].Confidence is not < .5f && pose.Points[b].Confidence is not < .5f)
                            g.DrawLine(pen,pose.Points[a].Position,pose.Points[b].Position);
                    foreach(var point in pose.Points.Where(k=>k.Confidence is not < .5f))
                        g.DrawEllipse(pen,point.Position.X-3/scale,point.Position.Y-3/scale,6/scale,6/scale);
                }
                break;
        }
    }
    protected override void Dispose(bool disposing) { if(disposing) SetResult(null); base.Dispose(disposing); }
}
