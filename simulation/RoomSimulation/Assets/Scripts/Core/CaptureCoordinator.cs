using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class CaptureCoordinator : MonoBehaviour
{
    [SerializeField]
    private uint metadataResendEvery = 30;

    private static CaptureCoordinator instance;
    private static readonly Dictionary<CameraStreamer, int> streamerFps = new Dictionary<CameraStreamer, int>();
    private static readonly List<CameraStreamer> streamers = new List<CameraStreamer>();

    private float interval = 1f / 15f;
    private uint syncId = 0;

    private static void EnsureInstance()
    {
        if (instance != null)
        {
            return;
        }

        GameObject go = new GameObject("CaptureCoordinator");
        instance = go.AddComponent<CaptureCoordinator>();
        DontDestroyOnLoad(go);
    }

    public static void Register(CameraStreamer streamer, int fps)
    {
        if (streamer == null)
        {
            return;
        }

        EnsureInstance();

        int clampedFps = Mathf.Max(1, fps);
        streamerFps[streamer] = clampedFps;
        if (!streamers.Contains(streamer))
        {
            streamers.Add(streamer);
        }

        instance.RecomputeInterval();
    }

    public static void Unregister(CameraStreamer streamer)
    {
        if (streamer == null)
        {
            return;
        }

        streamers.Remove(streamer);
        streamerFps.Remove(streamer);

        if (instance != null)
        {
            instance.RecomputeInterval();
        }
    }

    private void RecomputeInterval()
    {
        int maxFps = 1;
        foreach (KeyValuePair<CameraStreamer, int> kv in streamerFps)
        {
            if (kv.Value > maxFps)
            {
                maxFps = kv.Value;
            }
        }

        interval = 1f / maxFps;
    }

    private void Start()
    {
        StartCoroutine(CoordinateLoop());
    }

    private IEnumerator CoordinateLoop()
    {
        var eof = new WaitForEndOfFrame();
        float next = 0f;

        while (true)
        {
            yield return eof;

            float now = Time.realtimeSinceStartup;
            if (now < next)
            {
                continue;
            }

            next = now + interval;
            syncId++;
            uint ts = (uint)(Time.realtimeSinceStartupAsDouble * 1000.0);
            bool resend = metadataResendEvery > 0 && (syncId % metadataResendEvery == 0);

            foreach (CameraStreamer s in streamers.ToArray())
            {
                if (s != null && s.isActiveAndEnabled)
                {
                    s.CaptureAndSendSynced(syncId, ts, resend);
                }
            }
        }
    }

    private void OnDestroy()
    {
        if (instance == this)
        {
            instance = null;
        }
    }
}
