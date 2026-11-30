using System.Security.Cryptography;
using System.Text.Json;
using yolo_vision;
using YoloVision.Contracts;

internal static class Program
{
    private static void Check(bool ok,string message) { if(!ok) throw new InvalidDataException(message); }
    [STAThread]
    private static void Main(string[] args)
    {
        string root=Path.GetFullPath(args[0]), samples=Path.GetFullPath(args[1]);
        var catalog=PluginCatalog.Scan(Path.Combine(root,"Plugins"));
        Check(catalog.Errors.Count==0 && catalog.Models.Count==3,string.Join("\n",catalog.Errors));
        using var gold=JsonDocument.Parse(File.ReadAllText(Path.Combine(samples,"reference.json")));
        foreach(var entry in catalog.Models)
        {
            var reference=gold.RootElement.GetProperty(entry.Model.Id);
            using(var weights=File.OpenRead(Path.Combine(entry.Directory,entry.Model.Weights)))
                Check(Convert.ToHexString(SHA256.HashData(weights)).Equals(reference.GetProperty("sha256").GetString(),StringComparison.OrdinalIgnoreCase),"模型指纹不匹配");
            using var loaded=new LoadedSession(entry);
            foreach(string photo in new[]{"bus","empty"})
            {
                using var bitmap=new Bitmap(Path.Combine(samples,photo+".png"));
                var frame=Images.Read(bitmap);
                var result=loaded.Session.PredictAsync(frame,new(),CancellationToken.None).AsTask().GetAwaiter().GetResult();
                var expected=reference.GetProperty(photo);
                Check(result.Task==entry.Model.Task && result.Info.ModelId==entry.Model.Id && result.Info.Width==frame.Width && result.Info.Height==frame.Height,"结果元数据错误");
                if(result is ClassificationResult cls)
                {
                    var best=cls.Classes.OrderByDescending(c=>c.Score).Take(5).ToArray();
                    var error=0f;
                    for(int i=0;i<5;i++)
                    {
                        Check(best[i].Id==expected[i][0].GetInt32(),$"Top-5 排名 {i} 实测 {best[i].Id} 预期 {expected[i][0]}");
                        error=Math.Max(error,Math.Abs(best[i].Score-expected[i][1].GetSingle()));
                    }
                    Check(error<=.015f,$"分类分数差 {error}");
                    Console.WriteLine($"{entry.Model.Id} / {photo}: Top-5 OK, max score delta {error:F5}");
                }
                else
                {
                    var seg=result as InstanceSegmentationResult;
                    var objects=seg?.Instances.Select(s=>s.Object).ToArray() ?? ((DetectionResult)result).Objects.ToArray();
                    Check(objects.Length==expected.GetArrayLength(),$"{photo} 数量 {objects.Length}, 预期 {expected.GetArrayLength()}");
                    float boxDelta=0,scoreDelta=0,minIou=1;
                    for(int i=0;i<objects.Length;i++)
                    {
                        var d=objects[i]; var b=d.Bounds;
                        var e=expected[i]; Check(d.Class.Id==e[5].GetSingle(),"类别不符");
                        float[] coords=[b.Left,b.Top,b.Right,b.Bottom];
                        for(int k=0;k<4;k++) boxDelta=Math.Max(boxDelta,Math.Abs(coords[k]-e[k].GetSingle()));
                        scoreDelta=Math.Max(scoreDelta,Math.Abs(d.Class.Score-e[4].GetSingle()));
                        if(seg!=null)
                        {
                            using var mask=new Bitmap(Path.Combine(samples,$"{photo}-mask-{i}.png"));
                            minIou=Math.Min(minIou,MaskIou(Images.Read(mask),seg.Instances[i].Mask));
                        }
                    }
                    Console.WriteLine($"{entry.Model.Id} / {photo}: {objects.Length} objects, max box delta {boxDelta:F3}px, score delta {scoreDelta:F5}, min mask IoU {minIou:F4}");
                    Check(boxDelta<=3 && scoreDelta<=.025f && minIou>=.97f,"参考结果误差超过验收阈值");
                }
                using var canvas=new InspectionCanvas { Size=new(640,480) };
                canvas.SetImage(bitmap); canvas.SetResult(result); canvas.Selected=0;
                using var rendered=new Bitmap(640,480);
                canvas.DrawToBitmap(rendered,canvas.ClientRectangle);
            }
        }
        for(int i=0;i<4;i++)
        {
            var (photo,result)=DisplaySamples.Create(i);
            using(photo)
            using(var canvas=new InspectionCanvas { Size=new(640,480) })
            using(var rendered=new Bitmap(640,480))
            {
                canvas.SetImage(photo); canvas.SetResult(result); canvas.DrawToBitmap(rendered,canvas.ClientRectangle);
                Console.WriteLine($"Rendered fixture: {result.Task}");
            }
        }
        CatalogLifecycle(catalog.Models[0]);
        WorkbenchSmoke.Run(root);
    }

    private static float MaskIou(ImageFrame expected,InstanceMask actual)
    {
        long intersection=0,union=0; var r=actual.Region;
        for(int y=0;y<expected.Height;y++)
            for(int x=0;x<expected.Width;x++)
            {
                bool a=expected.Rgb24.Span[y*expected.Stride+3*x]!=0;
                bool b=r.Contains(x,y) && actual.Pixels.Span[(y-r.Y)*r.Width+x-r.X]!=0;
                if(a&&b) intersection++; if(a||b) union++;
            }
        return union==0 ? 1 : (float)intersection/union;
    }

    private static void CatalogLifecycle(ModelEntry source)
    {
        string sandbox=Directory.CreateTempSubdirectory("yolovision-acceptance-").FullName;
        try
        {
            string root=Directory.CreateDirectory(Path.Combine(sandbox,"Plugins")).FullName;
            Check(PluginCatalog.Scan(root).Models.Count==0,"空目录");
            string dest=Directory.CreateDirectory(Path.Combine(root,"Reference")).FullName;
            foreach(var file in Directory.EnumerateFiles(source.Directory,"*",SearchOption.AllDirectories))
            {
                string path=Path.Combine(dest,Path.GetRelativePath(source.Directory,file));
                Directory.CreateDirectory(Path.GetDirectoryName(path)!); File.Copy(file,path);
            }
            Check(PluginCatalog.Scan(root).Models.Count==3,"新增");
            Directory.CreateDirectory(Path.Combine(root,"Broken"));
            File.Delete(Path.Combine(dest,source.Model.Weights));
            var damaged=PluginCatalog.Scan(root);
            Check(damaged.Models.Count==2 && damaged.Errors.Count==2,"缺失文件隔离");
            Directory.Move(dest,Path.Combine(sandbox,"Removed"));
            Check(PluginCatalog.Scan(root).Models.Count==0,"移除");
            Console.WriteLine("Catalog: empty / added / missing weight / broken manifest / removed OK");
        }
        finally { Directory.Delete(sandbox,true); }
    }
}
