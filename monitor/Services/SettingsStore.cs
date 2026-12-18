using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class ApiSecrets
{
    public string GeminiApiKey { get; set; } = "";
    public string XaiApiKey { get; set; } = "";
}

public sealed class SettingsStore
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };
    private readonly string _stateDir;
    private readonly string _settingsPath;
    private readonly string _secretsPath;

    public SettingsStore(string stateDir)
    {
        _stateDir = stateDir;
        _settingsPath = Path.Combine(stateDir, "monitor-settings.json");
        _secretsPath = Path.Combine(stateDir, "monitor-secrets.bin");
    }

    public string StateDir => _stateDir;

    public AppSettings LoadSettings()
    {
        try
        {
            if (!File.Exists(_settingsPath)) return AppSettings.Default;
            var loaded = JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(_settingsPath), JsonOpts);
            return loaded ?? AppSettings.Default;
        }
        catch
        {
            return AppSettings.Default;
        }
    }

    public void SaveSettings(AppSettings settings)
    {
        Directory.CreateDirectory(_stateDir);
        string tmp = _settingsPath + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(settings, JsonOpts));
        File.Move(tmp, _settingsPath, overwrite: true);
    }

    public ApiSecrets LoadSecrets()
    {
        try
        {
            if (!File.Exists(_secretsPath)) return new ApiSecrets();
            byte[] encrypted = File.ReadAllBytes(_secretsPath);
            byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
            return JsonSerializer.Deserialize<ApiSecrets>(Encoding.UTF8.GetString(plain)) ?? new ApiSecrets();
        }
        catch
        {
            return new ApiSecrets();
        }
    }

    public void SaveSecrets(ApiSecrets secrets)
    {
        Directory.CreateDirectory(_stateDir);
        byte[] plain = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(secrets));
        byte[] encrypted = ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser);
        string tmp = _secretsPath + ".tmp";
        File.WriteAllBytes(tmp, encrypted);
        File.Move(tmp, _secretsPath, overwrite: true);
    }
}
