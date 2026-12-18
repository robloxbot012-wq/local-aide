using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed record CursorAuthMaterial(string AccessToken, string PrivateKeyD, string X, string Y, string BackendUrl);

public readonly record struct StoredAuthRead(CursorAuthMaterial? Material, string? Warning);

public sealed record AccountPullResult(bool Ok, IReadOnlyList<UsageRecord> Records, string? Warning);

public sealed class CursorAccountUsage
{
    public const string DefaultBackend = "https://api2.cursor.sh";
    public const string CacheKey = "cursor-account:GetFilteredUsageEvents";
    public const int PageSize = 500;
    public const int MaxPages = 100;
    public static readonly TimeSpan MinimumInterval = TimeSpan.FromHours(1);
    public static readonly TimeSpan RecentWindow = TimeSpan.FromHours(48);
    public static readonly TimeSpan MaxPullDuration = TimeSpan.FromSeconds(18);

    private const string SafeStoragePrefix = "cursor-safe-storage:v1:";
    private const string ServicePath = "/aiserver.v1.DashboardService/GetFilteredUsageEvents";

    private readonly HttpClient _http;

    public CursorAccountUsage(HttpClient http)
    {
        _http = http;
    }

    public static StoredAuthRead ReadStoredAuth(DateTimeOffset nowUtc)
    {
        try
        {
            string dbPath = System.IO.Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "Cursor", "User", "globalStorage", "state.vscdb");
            var rows = SafeSqliteReader.ReadWithSnapshot(dbPath, ReadAuthRows);
            if (rows == null || !rows.TryGetValue("cursorAuth/accessToken", out string? wrappedToken) || string.IsNullOrWhiteSpace(wrappedToken))
                return new StoredAuthRead(null, "Cursor account: not signed in.");
            if (!rows.TryGetValue("cursorAuth/dpopKey", out string? dpopRaw) || string.IsNullOrWhiteSpace(dpopRaw))
                return new StoredAuthRead(null, "Cursor account: DPoP key unreadable.");

            string accessToken = UnwrapSecret(wrappedToken);
            if (string.IsNullOrWhiteSpace(accessToken) || IsExpired(accessToken, nowUtc))
                return new StoredAuthRead(null, "Cursor account: not signed in.");
            if (!TryReadDpop(dpopRaw, out string d, out string x, out string y))
                return new StoredAuthRead(null, "Cursor account: DPoP key unreadable.");

            rows.TryGetValue("cursorAuth/storedServerBackendUrl", out string? backendRaw);
            return new StoredAuthRead(new CursorAuthMaterial(accessToken, d, x, y, NormalizeBackend(backendRaw)), null);
        }
        catch (OperationCanceledException) { throw; }
        catch
        {
            return new StoredAuthRead(null, "Cursor account: not signed in.");
        }
    }

    public async Task<AccountPullResult> PullAsync(
        CursorAuthMaterial auth,
        DateTimeOffset startUtc,
        DateTimeOffset endUtc,
        CancellationToken ct)
    {
        string url = auth.BackendUrl.TrimEnd('/') + ServicePath;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var first = await FetchPageAsync(auth, url, startUtc, endUtc, 1, null, ct);
        if (!first.Ok || first.Body == null)
            return new AccountPullResult(false, Array.Empty<UsageRecord>(), first.Warning ?? "Cursor account: usage request failed (network).");
        if (!CursorUsageEventParser.TryParse(first.Body, out var firstRecords, out int firstRawCount))
            return new AccountPullResult(false, Array.Empty<UsageRecord>(), "Cursor account: usage request failed (HTTP 200).");

        string? activeNonce = first.NextNonce;
        int total = ReadTotal(first.Body);
        var records = new List<UsageRecord>(firstRecords);
        if (firstRawCount == 0 || (firstRawCount < PageSize && total <= firstRawCount))
            return new AccountPullResult(true, records, null);

        int pages = total > 0
            ? (int)Math.Min(int.MaxValue, ((long)total + PageSize - 1L) / PageSize)
            : MaxPages;
        int lastPage = Math.Min(Math.Max(pages, 1), MaxPages);
        bool hitBudget = false;
        for (int page = 2; page <= lastPage; page++)
        {
            if (sw.Elapsed >= MaxPullDuration)
            {
                hitBudget = true;
                break;
            }
            var next = await FetchPageAsync(auth, url, startUtc, endUtc, page, activeNonce, ct);
            if (!string.IsNullOrEmpty(next.NextNonce))
                activeNonce = next.NextNonce;
            if (!next.Ok || next.Body == null)
            {
                if (records.Count > 0)
                    return new AccountPullResult(true, records, next.Warning ?? "Cursor account: usage request failed (network).");
                return new AccountPullResult(false, Array.Empty<UsageRecord>(), next.Warning ?? "Cursor account: usage request failed (network).");
            }
            if (!CursorUsageEventParser.TryParse(next.Body, out var pageRecords, out int pageRawCount))
            {
                if (records.Count > 0)
                    return new AccountPullResult(true, records, "Cursor account: usage request failed (HTTP 200).");
                return new AccountPullResult(false, Array.Empty<UsageRecord>(), "Cursor account: usage request failed (HTTP 200).");
            }
            records.AddRange(pageRecords);
            if (pageRawCount == 0 || (pageRawCount < PageSize && total <= page * PageSize))
                return new AccountPullResult(true, records, null);
        }

        string? warning = (pages > MaxPages || hitBudget)
            ? $"Cursor account: usage truncated at {records.Count.ToString("N0", CultureInfo.InvariantCulture)} events."
            : null;
        return new AccountPullResult(true, records, warning);
    }

    private async Task<PageFetch> FetchPageAsync(
        CursorAuthMaterial auth,
        string url,
        DateTimeOffset startUtc,
        DateTimeOffset endUtc,
        int page,
        string? nonce,
        CancellationToken ct)
    {
        var response = await SendAsync(auth, url, startUtc, endUtc, page, nonce, ct);
        string? nextNonce = !string.IsNullOrEmpty(response.Nonce) ? response.Nonce : nonce;
        if (response.Status == HttpStatusCode.Unauthorized && !string.IsNullOrEmpty(response.Nonce) && !string.Equals(response.Nonce, nonce, StringComparison.Ordinal))
        {
            response.DisposeBody();
            response = await SendAsync(auth, url, startUtc, endUtc, page, response.Nonce, ct);
            if (!string.IsNullOrEmpty(response.Nonce))
                nextNonce = response.Nonce;
        }

        if (response.Status != HttpStatusCode.OK)
        {
            string warning = response.NotLoggedIn
                ? "Cursor account: usage request failed (HTTP 401 ERROR_NOT_LOGGED_IN)."
                : $"Cursor account: usage request failed (HTTP {(int)response.Status}).";
            return PageFetch.Fail(warning, nextNonce);
        }

        return PageFetch.Success(response.Body, nextNonce);
    }

    private async Task<RawResponse> SendAsync(
        CursorAuthMaterial auth,
        string url,
        DateTimeOffset startUtc,
        DateTimeOffset endUtc,
        int page,
        string? nonce,
        CancellationToken ct)
    {
        string proof = CreateProof(auth, url, nonce);
        var payload = new JsonObject
        {
            ["teamId"] = 0,
            ["startDate"] = startUtc.ToUnixTimeMilliseconds(),
            ["endDate"] = endUtc.ToUnixTimeMilliseconds(),
            ["page"] = page,
            ["pageSize"] = PageSize
        };
        using var request = new HttpRequestMessage(HttpMethod.Post, url);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", auth.AccessToken);
        request.Headers.TryAddWithoutValidation("DPoP", proof);
        byte[] bytes = Encoding.UTF8.GetBytes(payload.ToJsonString());
        request.Content = new ByteArrayContent(bytes);
        request.Content.Headers.ContentType = new MediaTypeHeaderValue("application/json");

        using HttpResponseMessage response = await _http.SendAsync(request, ct);
        string body = await response.Content.ReadAsStringAsync();
        string? nextNonce = null;
        if (response.Headers.TryGetValues("DPoP-Nonce", out var values))
        {
            foreach (var value in values)
            {
                if (!string.IsNullOrWhiteSpace(value)) { nextNonce = value; break; }
            }
        }
        bool notLoggedIn = (int)response.StatusCode == 401 && body.Contains("ERROR_NOT_LOGGED_IN", StringComparison.Ordinal);
        return new RawResponse(response.StatusCode, body, nextNonce, notLoggedIn);
    }

    public static string CreateProof(CursorAuthMaterial auth, string url, string? nonce)
    {
        var header = new JsonObject
        {
            ["typ"] = "dpop+jwt",
            ["alg"] = "ES256",
            ["jwk"] = new JsonObject
            {
                ["kty"] = "EC",
                ["crv"] = "P-256",
                ["x"] = auth.X,
                ["y"] = auth.Y
            }
        };
        var payload = new JsonObject
        {
            ["jti"] = Guid.NewGuid().ToString("N"),
            ["htm"] = "POST",
            ["htu"] = url,
            ["iat"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds()
        };
        if (!string.IsNullOrEmpty(nonce))
            payload["nonce"] = nonce;

        string signingInput = Base64Url(Encoding.UTF8.GetBytes(header.ToJsonString()))
            + "."
            + Base64Url(Encoding.UTF8.GetBytes(payload.ToJsonString()));
        using var ec = ECDsa.Create();
        ec.ImportParameters(new ECParameters
        {
            Curve = ECCurve.NamedCurves.nistP256,
            D = Base64UrlDecode(auth.PrivateKeyD),
            Q = new ECPoint
            {
                X = Base64UrlDecode(auth.X),
                Y = Base64UrlDecode(auth.Y)
            }
        });
        byte[] signature = ec.SignData(Encoding.ASCII.GetBytes(signingInput), HashAlgorithmName.SHA256, DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
        return signingInput + "." + Base64Url(signature);
    }

    private static Dictionary<string, string>? ReadAuthRows(Microsoft.Data.Sqlite.SqliteConnection conn)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        using var cmd = conn.CreateCommand();
        cmd.CommandText = @"
SELECT key, value FROM ItemTable
WHERE key IN ('cursorAuth/accessToken', 'cursorAuth/dpopKey', 'cursorAuth/storedServerBackendUrl');";
        using var reader = cmd.ExecuteReader();
        while (reader.Read())
        {
            if (reader.IsDBNull(0) || reader.IsDBNull(1)) continue;
            map[reader.GetString(0)] = reader.GetString(1);
        }
        return map;
    }

    private static string UnwrapSecret(string stored)
    {
        if (!stored.StartsWith(SafeStoragePrefix, StringComparison.Ordinal)) return stored;
        byte[] blob = Convert.FromBase64String(stored.Substring(SafeStoragePrefix.Length));
        return Encoding.UTF8.GetString(DecryptOsCrypt(blob));
    }

    private static bool TryReadDpop(string stored, out string d, out string x, out string y)
    {
        d = string.Empty;
        x = string.Empty;
        y = string.Empty;
        try
        {
            return TryReadDpopCore(stored, out d, out x, out y);
        }
        catch
        {
            return false;
        }
    }

    private static bool TryReadDpopCore(string stored, out string d, out string x, out string y)
    {
        d = string.Empty;
        x = string.Empty;
        y = string.Empty;
        using var doc = JsonDocument.Parse(stored);
        byte[] plain;
        if (doc.RootElement.TryGetProperty("type", out var typeEl)
            && typeEl.GetString() == "Buffer"
            && doc.RootElement.TryGetProperty("data", out var dataEl)
            && dataEl.ValueKind == JsonValueKind.Array)
        {
            var buffer = new byte[dataEl.GetArrayLength()];
            int i = 0;
            foreach (var item in dataEl.EnumerateArray())
            {
                buffer[i++] = (byte)item.GetInt32();
            }
            plain = DecryptOsCrypt(buffer);
        }
        else
        {
            plain = Encoding.UTF8.GetBytes(stored);
        }

        using var keyDoc = JsonDocument.Parse(plain);
        var root = keyDoc.RootElement;
        if (!root.TryGetProperty("privateKeyD", out var dEl) || dEl.ValueKind != JsonValueKind.String)
            return false;
        if (!root.TryGetProperty("publicJwk", out var jwk) || jwk.ValueKind != JsonValueKind.Object)
            return false;
        if (!jwk.TryGetProperty("x", out var xEl) || !jwk.TryGetProperty("y", out var yEl))
            return false;
        d = dEl.GetString() ?? string.Empty;
        x = xEl.GetString() ?? string.Empty;
        y = yEl.GetString() ?? string.Empty;
        return d.Length > 0 && x.Length > 0 && y.Length > 0;
    }

    private static byte[] DecryptOsCrypt(byte[] blob)
    {
        if (blob.Length < 3 + 12 + 16) throw new CryptographicException();
        byte[] key = LoadOsCryptKey();
        byte[] nonce = new byte[12];
        Buffer.BlockCopy(blob, 3, nonce, 0, 12);
        int cipherLen = blob.Length - 3 - 12 - 16;
        byte[] cipher = new byte[cipherLen];
        byte[] tag = new byte[16];
        Buffer.BlockCopy(blob, 3 + 12, cipher, 0, cipherLen);
        Buffer.BlockCopy(blob, blob.Length - 16, tag, 0, 16);
        byte[] plain = new byte[cipherLen];
        using var aes = new AesGcm(key);
        aes.Decrypt(nonce, cipher, tag, plain);
        return plain;
    }

    private static byte[] LoadOsCryptKey()
    {
        string path = System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
            "Cursor", "Local State");
        using var doc = JsonDocument.Parse(System.IO.File.ReadAllText(path));
        string encoded = doc.RootElement.GetProperty("os_crypt").GetProperty("encrypted_key").GetString()
            ?? throw new CryptographicException();
        byte[] raw = Convert.FromBase64String(encoded);
        if (raw.Length < 6) throw new CryptographicException();
        byte[] protectedKey = new byte[raw.Length - 5];
        Buffer.BlockCopy(raw, 5, protectedKey, 0, protectedKey.Length);
        return ProtectedData.Unprotect(protectedKey, null, DataProtectionScope.CurrentUser);
    }

    private static bool IsExpired(string jwt, DateTimeOffset nowUtc)
    {
        string[] parts = jwt.Split('.');
        if (parts.Length < 2) return false;
        try
        {
            using var doc = JsonDocument.Parse(Encoding.UTF8.GetString(Base64UrlDecode(parts[1])));
            if (!doc.RootElement.TryGetProperty("exp", out var exp) || !exp.TryGetInt64(out long sec))
                return false;
            return sec <= nowUtc.ToUnixTimeSeconds();
        }
        catch
        {
            return false;
        }
    }

    private static string NormalizeBackend(string? stored)
    {
        if (!string.IsNullOrWhiteSpace(stored)
            && Uri.TryCreate(stored.Trim(), UriKind.Absolute, out var uri)
            && uri.Scheme.Equals("https", StringComparison.OrdinalIgnoreCase))
            return uri.GetLeftPart(UriPartial.Authority);
        return DefaultBackend;
    }

    private static int ReadTotal(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.TryGetProperty("totalUsageEventsCount", out var total) && total.TryGetInt32(out int n))
                return n;
        }
        catch (JsonException)
        {
        }
        return 0;
    }

    private static string Base64Url(byte[] data)
        => Convert.ToBase64String(data).TrimEnd('=').Replace('+', '-').Replace('/', '_');

    private static byte[] Base64UrlDecode(string text)
    {
        string padded = text.Replace('-', '+').Replace('_', '/');
        int mod = padded.Length % 4;
        if (mod == 2) padded += "==";
        else if (mod == 3) padded += "=";
        return Convert.FromBase64String(padded);
    }

    private readonly struct RawResponse
    {
        public RawResponse(HttpStatusCode status, string? body, string? nonce, bool notLoggedIn)
        {
            Status = status;
            Body = body;
            Nonce = nonce;
            NotLoggedIn = notLoggedIn;
        }

        public HttpStatusCode Status { get; }
        public string? Body { get; }
        public string? Nonce { get; }
        public bool NotLoggedIn { get; }

        public void DisposeBody() { }
    }

    private readonly struct PageFetch
    {
        private PageFetch(bool ok, string? body, string? warning, string? nextNonce)
        {
            Ok = ok;
            Body = body;
            Warning = warning;
            NextNonce = nextNonce;
        }

        public bool Ok { get; }
        public string? Body { get; }
        public string? Warning { get; }
        public string? NextNonce { get; }

        public static PageFetch Success(string? body, string? nextNonce = null) => new(true, body, null, nextNonce);
        public static PageFetch Fail(string warning, string? nextNonce = null) => new(false, null, warning, nextNonce);
    }
}
