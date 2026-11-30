using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using System.Text.Json.Serialization;
using YoloVision.Contracts;

namespace yolo_vision;

internal sealed record Manifest(string Id, string Version, int ApiVersion, string Assembly, string EntryType, ModelSpec[] Models);
internal sealed record ModelEntry(string Directory, Manifest Package, ModelSpec Model)
{
    public override string ToString() => Model.Name;
}
internal sealed class PluginCatalog
{
    private static readonly JsonSerializerOptions Json = new() {
        PropertyNameCaseInsensitive = true, Converters = { new JsonStringEnumConverter(allowIntegerValues:false) }
    };
    public List<ModelEntry> Models { get; } = [];
    public List<string> Errors { get; } = [];

    private static string RequireFile(string directory, string relative)
    {
        if (string.IsNullOrWhiteSpace(relative) || Path.IsPathRooted(relative)) throw new InvalidDataException("需要包内相对路径。");
        string path = Path.GetFullPath(relative, directory);
        if (!path.StartsWith(directory + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"路径超出插件目录 {relative}");
        if (!File.Exists(path)) throw new FileNotFoundException($"缺少文件 {relative}",path);
        return path;
    }

    public static PluginCatalog Scan(string root)
    {
        var catalog = new PluginCatalog();
        if (!Directory.Exists(root)) return catalog;
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string dir in Directory.GetDirectories(Path.GetFullPath(root)).Order(StringComparer.OrdinalIgnoreCase))
        {
            try
            {
                var manifest = JsonSerializer.Deserialize<Manifest>(File.ReadAllText(Path.Combine(dir,"plugin.json")),Json)
                               ?? throw new InvalidDataException("清单为空。");
                if (manifest.ApiVersion != 1 || string.IsNullOrWhiteSpace(manifest.Id) || string.IsNullOrWhiteSpace(manifest.EntryType)
                    || !Version.TryParse(manifest.Version,out _) || manifest.Models is not {Length: >0})
                    throw new InvalidDataException("接口版本或插件清单字段无效。");
                RequireFile(dir,manifest.Assembly);
                foreach (var model in manifest.Models)
                {
                    try
                    {
                        if (model is null || string.IsNullOrWhiteSpace(model.Id) || string.IsNullOrWhiteSpace(model.Name)
                            || string.IsNullOrWhiteSpace(model.Decoder)) throw new InvalidDataException("模型字段不完整。");
                        RequireFile(dir,model.Weights);
                        if (model.Labels != null) RequireFile(dir,model.Labels);
                        if (!ids.Add(model.Id)) throw new InvalidDataException($"模型 ID 重复 {model.Id}");
                        catalog.Models.Add(new(dir,manifest,model));
                    }
                    catch (Exception e) { catalog.Errors.Add($"{Path.GetFileName(dir)} / {model?.Id} · {e.Message}"); }
                }
            }
            catch (Exception e) { catalog.Errors.Add($"{Path.GetFileName(dir)} · {e.Message}"); }
        }
        return catalog;
    }
}
internal sealed class PluginContext(string entry) : AssemblyLoadContext(isCollectible:true)
{
    private readonly AssemblyDependencyResolver resolver = new(entry);
    protected override Assembly? Load(AssemblyName name)
    {
        var shared = typeof(IYoloPlugin).Assembly;
        if (name.Name == shared.GetName().Name) return shared;
        var path = resolver.ResolveAssemblyToPath(name);
        return path == null ? null : LoadFromAssemblyPath(path);
    }
    protected override IntPtr LoadUnmanagedDll(string name)
    {
        var path = resolver.ResolveUnmanagedDllToPath(name);
        if (path == null)
        {
            var file = Path.Combine(Path.GetDirectoryName(entry)!, Path.GetFileNameWithoutExtension(name) + ".dll");
            if (File.Exists(file)) path = file;
        }
        return path == null ? IntPtr.Zero : LoadUnmanagedDllFromPath(path);
    }
}
internal sealed class LoadedSession : IDisposable
{
    private readonly PluginContext context;
    public IYoloSession Session { get; }
    public LoadedSession(ModelEntry entry)
    {
        string path = Path.Combine(entry.Directory,entry.Package.Assembly);
        context = new(path);
        try
        {
            var type = context.LoadFromAssemblyPath(path).GetType(entry.Package.EntryType,true)!;
            var plugin = Activator.CreateInstance(type) as IYoloPlugin ?? throw new InvalidDataException("入口类型未实现 IYoloPlugin。");
            Session = plugin.Open(entry.Model,entry.Directory);
        }
        catch { context.Unload(); throw; }
    }
    public void Dispose()
    {
        try { Session.Dispose(); }
        finally { context.Unload(); }
    }
}
