using YoloVision.Contracts;

namespace yolo_vision;

public partial class Form1 : Form
{
    private static readonly Color PanelTone=Color.FromArgb(29,37,46), Background=Color.FromArgb(19,25,32),
        Accent=Color.FromArgb(65,219,192), Muted=Color.FromArgb(160,177,189);
    private readonly InspectionCanvas canvas=new() { Dock=DockStyle.Fill };
    private readonly ComboBox models=new() { DropDownStyle=ComboBoxStyle.DropDownList, Width=202 };
    private readonly ListBox rows=new() { Dock=DockStyle.Fill,BorderStyle=BorderStyle.None,IntegralHeight=false };
    private readonly Label status=Caption("就绪"), file=Caption("未打开图像"), count=Caption("推理结果"), version=Caption("");
    private readonly Label detail=Caption("");
    private YoloResult? displayed;
    private readonly NumericUpDown confidence=Threshold(.25m), iou=Threshold(.45m);
    private readonly TrackBar opacity=new() { Minimum=0, Maximum=100, Value=50, Width=200, TickStyle=TickStyle.None, Height=30, AutoSize=false };
    private readonly Button run=Button("运行推理"), cancel=Button("取消"), refresh=Button("刷新算法"), open=Button("打开图像…"), samples=Button("查看展示样例");
    private readonly FlowLayoutPanel thresholds=Stack(), maskSettings=Stack();
    private readonly ToolTip tips=new();
    private readonly ContextMenuStrip sampleMenu=new();
    private readonly Button diagnostics=Button("插件诊断");
    private List<string> errors=[];
    private Bitmap? photo;
    private ImageFrame? frame;
    private LoadedSession? session;
    private CancellationTokenSource? running;
    private bool closing, demo;
    private ModelEntry? Entry => models.SelectedItem as ModelEntry;

    public Form1()
    {
        InitializeComponent();
        Text="YOLO Vision  ·  视觉检测工作台";
        Font=new Font("Microsoft YaHei UI",9.5f);
        AutoScaleMode=AutoScaleMode.Dpi;
        MinimumSize=new(1020,620); ClientSize=new(1280,780); StartPosition=FormStartPosition.CenterScreen;
        BackColor=Background; ForeColor=Color.WhiteSmoke;
        var layout=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=3,RowCount=3,Padding=new(12) };
        layout.ColumnStyles.Add(new(SizeType.Absolute,230)); layout.ColumnStyles.Add(new(SizeType.Percent,100)); layout.ColumnStyles.Add(new(SizeType.Absolute,242));
        layout.RowStyles.Add(new(SizeType.Absolute,58)); layout.RowStyles.Add(new(SizeType.Percent,100)); layout.RowStyles.Add(new(SizeType.Absolute,40));
        Controls.Add(layout);
        var title=Caption("YOLO  /  视觉检测工作台",17,Color.White); title.ForeColor=Accent;
        layout.Controls.Add(title,0,0); layout.SetColumnSpan(title,3);
        var left=Stack(); left.Padding=new(9,12,6,8); left.Margin=new(0,0,8,0); left.BackColor=PanelTone; left.Dock=DockStyle.Fill; left.AutoSize=false; left.AutoScroll=true;
        layout.Controls.Add(left,0,1);
        left.Controls.Add(Caption("输入图像",10)); left.Controls.Add(open);
        left.Controls.Add(Caption("算法模型",10)); left.Controls.Add(models); left.Controls.Add(version); left.Controls.Add(refresh);
        thresholds.Controls.Add(Caption("置信度阈值")); thresholds.Controls.Add(confidence);
        thresholds.Controls.Add(Caption("IoU 阈值")); thresholds.Controls.Add(iou); left.Controls.Add(thresholds);
        run.BackColor=Accent; run.ForeColor=Background; left.Controls.Add(run); left.Controls.Add(cancel);
        left.Controls.Add(samples); left.Controls.Add(diagnostics);
        var center=new TableLayoutPanel { Dock=DockStyle.Fill, RowCount=2, ColumnCount=1, Margin=Padding.Empty,BackColor=PanelTone };
        center.RowStyles.Add(new(SizeType.Absolute,40)); center.RowStyles.Add(new(SizeType.Percent,100));
        center.Controls.Add(file); center.Controls.Add(canvas); layout.Controls.Add(center,1,1);
        tips.SetToolTip(canvas,"滚轮缩放 · 拖动平移 · 双击适应窗口");
        var right=new TableLayoutPanel { RowCount=4,ColumnCount=1,Dock=DockStyle.Fill,BackColor=PanelTone,Padding=new(10),Margin=new(8,0,0,0) };
        right.RowStyles.Add(new(SizeType.Absolute,40)); right.RowStyles.Add(new(SizeType.Percent,100)); right.RowStyles.Add(new(SizeType.AutoSize)); right.RowStyles.Add(new(SizeType.AutoSize));
        layout.Controls.Add(right,2,1); right.Controls.Add(count); right.Controls.Add(rows);
        rows.BackColor=PanelTone; rows.ForeColor=Color.WhiteSmoke; rows.HorizontalScrollbar=true;
        right.Controls.Add(detail); maskSettings.Controls.Add(Caption("叠加透明度")); maskSettings.Controls.Add(opacity); right.Controls.Add(maskSettings);
        layout.Controls.Add(status,0,2); layout.SetColumnSpan(status,3); status.AutoEllipsis=true; status.AutoSize=false; status.Dock=DockStyle.Fill;
        refresh.Click+=(_,_)=>Scan(); open.Click+=(_,_)=>OpenImage(); run.Click+=async (_,_)=>await Predict();
        cancel.Click+=(_,_)=>running?.Cancel(); diagnostics.Click+=(_,_)=>MessageBox.Show(this,string.Join(Environment.NewLine,errors),"插件诊断");
        models.SelectedIndexChanged+=(_,_)=>{ DropSession(); demo=false; ClearResult(); UpdateActions(); status.Text="就绪"; };
        rows.SelectedIndexChanged+=(_,_)=>SelectResult();
        opacity.ValueChanged+=(_,_)=>{canvas.Opacity=opacity.Value/100f;canvas.Invalidate();};
        for(int i=0;i<DisplaySamples.Names.Length;i++)
        {
            int kind=i;
            sampleMenu.Items.Add(DisplaySamples.Names[i],null,(_,_)=>ShowSample(kind));
        }
        sampleMenu.Items.Add("打开验收图像",null,(_,_)=>LoadFile(Path.Combine(AppContext.BaseDirectory,"Samples","bus.png")));
        samples.Click+=(_,_)=>sampleMenu.Show(samples,new Point(0,samples.Height));
        Shown+=(_,_)=>{ Scan(); var path=Path.Combine(AppContext.BaseDirectory,"Samples","bus.png"); if(File.Exists(path)) LoadFile(path); };
        FormClosing+=(_,e)=>{ if(running!=null) { e.Cancel=true; closing=true; running.Cancel(); } };
        FormClosed+=(_,_)=>{ DropSession(); photo?.Dispose(); tips.Dispose(); sampleMenu.Dispose(); };
    }
    private static FlowLayoutPanel Stack()=>new() { FlowDirection=FlowDirection.TopDown,WrapContents=false,AutoSize=true,Margin=Padding.Empty };
    private static Label Caption(string text,float size=9,Color? color=null)=>new() {
        Text=text,AutoSize=true,Anchor=AnchorStyles.Left,Margin=new(6,9,3,4),ForeColor=color??Muted,Font=new Font("Microsoft YaHei UI",size)
    };
    private static NumericUpDown Threshold(decimal value)=>new() { DecimalPlaces=2,Increment=.05m,Minimum=0,Maximum=1,Value=value,Width=200 };
    private static Button Button(string text)
    {
        var button=new Button { Text=text,FlatStyle=FlatStyle.Flat,BackColor=Color.FromArgb(43,55,66), ForeColor=Color.WhiteSmoke,Width=202,Height=34,Cursor=Cursors.Hand,Margin=new(3,5,3,2) };
        button.FlatAppearance.BorderSize=0; return button;
    }
    private void Scan()
    {
        string? id=Entry?.Model.Id;
        var catalog=PluginCatalog.Scan(Path.Combine(AppContext.BaseDirectory,"Plugins"));
        models.Items.Clear(); DropSession(); ClearResult(); demo=false;
        models.Items.AddRange(catalog.Models.Cast<object>().ToArray());
        if(models.Items.Count>0) models.SelectedIndex=Math.Max(0,catalog.Models.FindIndex(m=>m.Model.Id==id));
        errors=catalog.Errors;
        status.Text=$"发现 {catalog.Models.Count} 个模型  ·  {errors.Count} 条插件诊断"; UpdateActions();
    }
    private void DropSession() { session?.Dispose(); session=null; }
    private void OpenImage()
    {
        using var dialog=new OpenFileDialog { Filter="图像文件|*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff",InitialDirectory=Path.Combine(AppContext.BaseDirectory,"Samples") };
        if(dialog.ShowDialog(this)==DialogResult.OK) LoadFile(dialog.FileName);
    }
    private void LoadFile(string path)
    {
        try { using var original=new Bitmap(path); SetImage(new Bitmap(original),Path.GetFileName(path)); }
        catch(Exception e) { status.Text=$"打开失败 · {e.Message}"; }
    }
    private void SetImage(Bitmap image,string name)
    {
        ImageFrame pixels;
        try { pixels=Images.Read(image); } catch { image.Dispose(); throw; }
        canvas.SetImage(image); photo?.Dispose(); photo=image; frame=pixels;
        file.Text=$"{name}    {image.Width} × {image.Height}"; demo=false; ClearResult(); UpdateActions();
    }
    private void ShowSample(int kind)
    {
        var (image,result)=DisplaySamples.Create(kind); SetImage(image,"展示样例 · "+DisplaySamples.Names[kind]);
        demo=true; Present(result); status.Text="固定数据展示 · "+DisplaySamples.Names[kind]; UpdateActions();
    }
    private void ClearResult() { displayed=null; detail.Text=""; canvas.SetResult(null); rows.Items.Clear(); count.Text="推理结果"; maskSettings.Visible=false; }
    private void SelectResult()
    {
        int i=rows.SelectedIndex;
        canvas.Selected=i;
        Detection? obj=displayed switch {
            DetectionResult d when i>=0 && i<d.Objects.Count => d.Objects[i],
            InstanceSegmentationResult s when i>=0 && i<s.Instances.Count => s.Instances[i].Object,
            PoseResult p when i>=0 && i<p.Objects.Count => p.Objects[i].Object,
            _ => null
        };
        detail.Text=obj==null ? "" : $"原图位置   X {obj.Bounds.X:F1}   Y {obj.Bounds.Y:F1}\n尺寸   {obj.Bounds.Width:F1} × {obj.Bounds.Height:F1} px";
    }
    private void UpdateActions()
    {
        bool idle=running==null;
        run.Enabled=idle && frame!=null && Entry!=null; cancel.Enabled=!idle;
        models.Enabled=open.Enabled=refresh.Enabled=samples.Enabled=idle;
        thresholds.Visible=Entry!=null && Entry.Model.Task is YoloTask.Detection or YoloTask.InstanceSegmentation;
        thresholds.Enabled=idle; diagnostics.Enabled=errors.Count>0;
        version.Text=Entry==null ? "未加载算法包" : $"{Entry.Package.Id}  v{Entry.Package.Version}";
    }
    private async Task Predict()
    {
        if(Entry is not {} entry || frame is not {} image || running!=null) return;
        running=new(); var token=running.Token;
        demo=false; ClearResult(); UpdateActions(); status.Text=$"正在推理 · {entry.Model.Name}";
        var options=new PredictionOptions((float)confidence.Value,(float)iou.Value);
        try
        {
            var result=await Task.Run(async ()=>{
                session??=new(entry);
                return await session.Session.PredictAsync(image,options,token);
            },token);
            token.ThrowIfCancellationRequested();
            if(result.Task!=entry.Model.Task || result.Info.ModelId!=entry.Model.Id || result.Info.Width!=image.Width || result.Info.Height!=image.Height)
                throw new InvalidDataException("插件返回的任务、模型或图像尺寸与输入不一致。");
            Present(result); status.Text=$"推理完成  ·  {entry.Model.Id}  ·  {result.Info.Elapsed.TotalMilliseconds:F0} ms";
        }
        catch(OperationCanceledException) { status.Text="推理已取消"; }
        catch(Exception ex) { ClearResult(); DropSession(); status.Text=$"推理失败 · {ex.GetBaseException().Message}"; errors.Add(status.Text); }
        finally { running.Dispose(); running=null; UpdateActions(); if(closing) Close(); }
    }
    private void Present(YoloResult result)
    {
        displayed=result; canvas.SetResult(result);
        rows.Items.Clear();
        void Row(ClassScore c)=>rows.Items.Add($"{rows.Items.Count+1,2}    {c.Label}    {c.Score:P1}");
        switch(result)
        {
            case ClassificationResult c: foreach(var item in c.Classes.OrderByDescending(s=>s.Score).Take(5)) Row(item); break;
            case DetectionResult d: foreach(var item in d.Objects) Row(item.Class); break;
            case InstanceSegmentationResult s: foreach(var item in s.Instances) Row(item.Object.Class); break;
            case PoseResult p: foreach(var item in p.Objects) Row(item.Object.Class); break;
            case OrientedDetectionResult o: foreach(var item in o.Objects) Row(item.Class); break;
            case SemanticSegmentationResult s: foreach(var item in s.Labels) rows.Items.Add($"{item.Key}    {item.Value}"); break;
            case DepthResult d: rows.Items.Add($"深度单位   {d.Unit}"); break;
        }
        count.Text=(demo?"展示样例":result.Task==YoloTask.Classification?"分类排名":"推理结果")+$"   /   {rows.Items.Count}";
        if(rows.Items.Count==0) rows.Items.Add("未检出目标");
        maskSettings.Visible=result is InstanceSegmentationResult or SemanticSegmentationResult or DepthResult;
    }
}
