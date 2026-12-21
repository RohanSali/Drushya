using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// <summary>
/// Minimal .env + OS environment loader for the Unity simulation client.
/// Real OS environment variables always override values from simulation/.env.
/// </summary>
public static class EnvConfig
{
    private static Dictionary<string, string> loaded;

    private static void EnsureLoaded()
    {
        if (loaded != null)
        {
            return;
        }

        loaded = new Dictionary<string, string>(StringComparer.Ordinal);

        // Editor: Application.dataPath = <repo>/simulation/RoomSimulation/Assets
        // Build : Application.dataPath = <build_dir>/<app>_Data
        string[] candidates =
        {
            Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", ".env")),
            Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".env")),
            Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(), ".env")),
        };

        foreach (string path in candidates)
        {
            if (!File.Exists(path))
            {
                continue;
            }

            try
            {
                foreach (string rawLine in File.ReadAllLines(path))
                {
                    string line = rawLine.Trim();
                    if (string.IsNullOrEmpty(line) || line.StartsWith("#"))
                    {
                        continue;
                    }

                    int eq = line.IndexOf('=');
                    if (eq <= 0)
                    {
                        continue;
                    }

                    string key = line.Substring(0, eq).Trim();
                    string val = line.Substring(eq + 1).Trim().Trim('"', '\'');
                    if (!loaded.ContainsKey(key))
                    {
                        loaded[key] = val;
                    }
                }
                break;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"EnvConfig: Failed reading {path}: {ex.Message}");
            }
        }
    }

    public static string GetString(string key, string fallback)
    {
        string osVal = Environment.GetEnvironmentVariable(key);
        if (!string.IsNullOrWhiteSpace(osVal))
        {
            return osVal.Trim();
        }

        EnsureLoaded();
        if (loaded.TryGetValue(key, out string fileVal) && !string.IsNullOrWhiteSpace(fileVal))
        {
            return fileVal;
        }

        return fallback;
    }

    public static int GetInt(string key, int fallback)
    {
        string raw = GetString(key, null);
        if (!string.IsNullOrEmpty(raw) && int.TryParse(raw, out int parsed))
        {
            return parsed;
        }

        return fallback;
    }
}
