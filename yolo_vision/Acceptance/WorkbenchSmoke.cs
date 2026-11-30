using System.Diagnostics;
using System.Reflection;

internal static class WorkbenchSmoke
{
    internal static void Run(string publish)
    {
        AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY",publish+Path.DirectorySeparatorChar);
        Application.SetHighDpiMode(HighDpiMode.SystemAware);
        Application.EnableVisualStyles();
        var assembly=Assembly.LoadFrom(Path.Combine(publish,"yolo_vision.dll"));
        using var form=(Form)Activator.CreateInstance(assembly.GetType("yolo_vision.Form1",true)!)!;
        form.ShowInTaskbar=false; form.Opacity=0; form.Show();
        Application.DoEvents();
        var controls=Descendants(form).ToArray();
        var models=controls.OfType<ComboBox>().Single();
        var list=controls.OfType<ListBox>().Single();
        var run=controls.OfType<Button>().Single(b=>b.Text=="运行推理");
        int[] counts=[5,6,5];
        for(int i=0;i<3;i++)
        {
            models.SelectedIndex=i;
            if(list.Items.Count!=0) throw new InvalidDataException("切换模型后残留旧结果");
            run.PerformClick();
            var timer=Stopwatch.StartNew();
            while(!run.Enabled && timer.Elapsed<TimeSpan.FromSeconds(30)) { Application.DoEvents(); Thread.Sleep(5); }
            if(list.Items.Count!=counts[i]) throw new InvalidDataException("工作台推理失败 · "+string.Join(" / ",controls.OfType<Label>().Select(l=>l.Text)));
            list.SelectedIndex=1; Application.DoEvents();
            if(i==1)
            {
                using var screenshot=new Bitmap(form.ClientSize.Width,form.ClientSize.Height);
                form.DrawToBitmap(screenshot,new Rectangle(Point.Empty,screenshot.Size));
                var path=Path.GetFullPath("obj/workbench-preview.png");
                screenshot.Save(path);
            }
        }
        form.Close();
        Console.WriteLine("Published WinForms: three model switches / UI inference / row selection OK");
    }
    private static IEnumerable<Control> Descendants(Control parent)
    {
        foreach(Control child in parent.Controls)
        {
            yield return child;
            foreach(var nested in Descendants(child)) yield return nested;
        }
    }
}
