using System.Collections;
using UnityEngine;

public class CameraStreamer : MonoBehaviour
{
    [Header("Camera")]
    [SerializeField]
    private Camera targetCamera;

    [Header("Capture")]
    [SerializeField]
    private int width = 640;

    [SerializeField]
    private int height = 480;

    [SerializeField]
    private int jpegQuality = 75;

    [SerializeField]
    private int targetFPS = 15;

    [SerializeField]
    private int cameraId = 0;

    [SerializeField]
    private bool useCaptureCoordinator = true;

    [SerializeField]
    private bool verboseLogging = false;

    [Header("Networking")]
    [SerializeField]
    private WebSocketClient websocketClient;

    [Header("Metadata")]
    [SerializeField]
    private CameraMetadata cameraMetadata;

    [Header("Depth")]
    [SerializeField]
    private DepthCapture depthCapture;

    private RenderTexture renderTexture;
    private Texture2D texture;

    private uint frameId = 0;

    private void Start()
    {
        targetFPS = Mathf.Max(1, EnvConfig.GetInt("DRUSHYA_TARGET_FPS", targetFPS));
        jpegQuality = Mathf.Clamp(EnvConfig.GetInt("DRUSHYA_JPEG_QUALITY", jpegQuality), 10, 100);

        if (targetCamera == null)
        {
            Debug.LogError("CameraStreamer: Target Camera is not assigned.");
            return;
        }

        if (cameraMetadata != null)
        {
            cameraId = cameraMetadata.CameraId;
        }

        StartCoroutine(InitializeAndCapture());
    }

    private IEnumerator InitializeAndCapture()
    {
        // Wait until WebSocket is connected
        while (websocketClient == null || !websocketClient.IsConnected)
        {
            yield return null;
        }

        Debug.Log("WebSocket ready. Starting camera capture.");

        // Create RenderTexture
        renderTexture = new RenderTexture(
            width,
            height,
            24,
            RenderTextureFormat.ARGB32
        );

        renderTexture.Create();

        // Create CPU-readable Texture2D
        texture = new Texture2D(
            width,
            height,
            TextureFormat.RGB24,
            false
        );

        // Assign the RenderTexture before generating metadata
        targetCamera.targetTexture = renderTexture;

        if (cameraMetadata != null)
        {
            string metadataJson = cameraMetadata.ToJson();

            _ = websocketClient.SendTextMessage(metadataJson);

            Debug.Log(
                $"Sent metadata for Camera {cameraMetadata.CameraId}"
            );
        }
        else
        {
            Debug.LogWarning(
                $"CameraStreamer on {gameObject.name}: " +
                "CameraMetadata is not assigned."
            );
        }

        Debug.Log(
            $"CameraStreamer initialized for {targetCamera.name} " +
            $"({width}x{height})"
        );

        if (useCaptureCoordinator)
        {
            CaptureCoordinator.Register(this, targetFPS);
        }
        else
        {
            // Start continuous streaming (legacy unsynced mode)
            StartCoroutine(StreamFrames());
        }
    }

    private IEnumerator StreamFrames()
    {
        float frameInterval = 1f / Mathf.Max(1, targetFPS);

        while (true)
        {
            float startTime = Time.time;

            yield return StartCoroutine(CaptureAndSend());

            float elapsed = Time.time - startTime;
            float remaining = frameInterval - elapsed;

            if (remaining > 0)
            {
                yield return new WaitForSeconds(remaining);
            }
        }
    }

    private IEnumerator CaptureAndSend()
    {
        // Wait until Unity has rendered the frame
        yield return new WaitForEndOfFrame();

        uint ts = (uint)(Time.realtimeSinceStartupAsDouble * 1000.0);
        CaptureNow(0, ts);
    }

    public void CaptureAndSendSynced(uint syncId, uint timestampMs, bool resendMetadata)
    {
        if (renderTexture == null || texture == null || websocketClient == null || !websocketClient.IsConnected)
        {
            return;
        }

        if (resendMetadata && cameraMetadata != null)
        {
            _ = websocketClient.SendTextMessage(cameraMetadata.ToJson());
        }

        CaptureNow(syncId, timestampMs);
    }

    private void CaptureNow(uint syncId, uint timestampMs)
    {
        // Remember current active RenderTexture
        RenderTexture previous = RenderTexture.active;

        // Make our camera's RenderTexture active
        RenderTexture.active = renderTexture;

        // Copy pixels from RenderTexture → Texture2D
        texture.ReadPixels(
            new Rect(0, 0, width, height),
            0,
            0
        );

        texture.Apply();

        RenderTexture.active = previous;

        // Capture depth for the same capture cycle
        float[] depthData = null;

        if (depthCapture != null)
        {
            depthData = depthCapture.CaptureDepthFrame();
        }

        byte[] jpegData = texture.EncodeToJPG(jpegQuality);

        frameId++;
        if (verboseLogging && depthData != null)
        {
            Debug.Log(
                $"[RGB-D] Camera = {targetCamera.name} | " +
                $"Camera Id = {cameraId} | " +
                $"Frame = {frameId} | Sync = {syncId}"
            );
        }

        byte[] packet = CreateRGBDPacket(
            jpegData,
            depthData,
            frameId,
            syncId,
            timestampMs
        );

        if (packet != null)
        {
            _ = websocketClient.Send(packet);
        }
    }

    private byte[] CreatePacket(byte[] jpegData)
    {
        byte[] packet = new byte[4 + jpegData.Length];

        packet[0] = (byte)((cameraId >> 24) & 0xFF);
        packet[1] = (byte)((cameraId >> 16) & 0xFF);
        packet[2] = (byte)((cameraId >> 8) & 0xFF);
        packet[3] = (byte)(cameraId & 0xFF);

        System.Buffer.BlockCopy(
            jpegData,
            0,
            packet,
            4,
            jpegData.Length
        );

        return packet;
    }

    private byte[] CreateRGBDPacket(
        byte[] jpegData,
        float[] depthData,
        uint currentFrameId,
        uint syncId,
        uint timestampMs
    )
    {
        if (depthData == null)
        {
            Debug.LogWarning(
                $"Camera {cameraId}: " +
                "Depth data is null."
            );

            return null;
        }

        // Convert float depth → uint16
        ushort[] depthUint16 = new ushort[depthData.Length];

        for (int i = 0; i < depthData.Length; i++)
        {
            float depth = depthData[i];

            if (float.IsNaN(depth) ||
                float.IsInfinity(depth) ||
                depth <= 0f)
            {
                depthUint16[i] = 0;
            }
            else
            {
                float scaled = depth * 1000f;

                scaled = Mathf.Clamp(
                    scaled,
                    0f,
                    65535f
                );

                depthUint16[i] =
                    (ushort)Mathf.RoundToInt(scaled);
            }
        }

        // Convert uint16 depth → bytes
        byte[] depthBytes = new byte[depthUint16.Length * 2];

        System.Buffer.BlockCopy(
            depthUint16,
            0,
            depthBytes,
            0,
            depthBytes.Length
        );

        // Header v2: 28 bytes
        // 0..3: 'D','R','S','2'
        // 4..7: camera_id (big-endian u32)
        // 8..11: frame_id (big-endian u32)
        // 12..15: sync_id (big-endian u32)
        // 16..19: timestamp_ms (big-endian u32)
        // 20..23: rgb_len (big-endian u32)
        // 24..27: depth_len (big-endian u32)
        int headerSize = 28;

        byte[] packet = new byte[
            headerSize +
            jpegData.Length +
            depthBytes.Length
        ];

        packet[0] = (byte)'D';
        packet[1] = (byte)'R';
        packet[2] = (byte)'S';
        packet[3] = (byte)'2';

        WriteUInt32(packet, 4, (uint)cameraId);
        WriteUInt32(packet, 8, currentFrameId);
        WriteUInt32(packet, 12, syncId);
        WriteUInt32(packet, 16, timestampMs);
        WriteUInt32(packet, 20, (uint)jpegData.Length);
        WriteUInt32(packet, 24, (uint)depthBytes.Length);

        // RGB
        System.Buffer.BlockCopy(
            jpegData,
            0,
            packet,
            headerSize,
            jpegData.Length
        );

        // Depth
        System.Buffer.BlockCopy(
            depthBytes,
            0,
            packet,
            headerSize + jpegData.Length,
            depthBytes.Length
        );

        return packet;
    }

    private void WriteUInt32(
        byte[] buffer,
        int offset,
        uint value
    )
    {
        buffer[offset] =
            (byte)((value >> 24) & 0xFF);

        buffer[offset + 1] =
            (byte)((value >> 16) & 0xFF);

        buffer[offset + 2] =
            (byte)((value >> 8) & 0xFF);

        buffer[offset + 3] =
            (byte)(value & 0xFF);
    }

    public uint CurrentFrameId
    {
        get { return frameId; }
    }

    private void OnDestroy()
    {
        CaptureCoordinator.Unregister(this);

        if (targetCamera != null)
        {
            targetCamera.targetTexture = null;
        }

        if (renderTexture != null)
        {
            renderTexture.Release();
            Destroy(renderTexture);
        }

        if (texture != null)
        {
            Destroy(texture);
        }
    }
}
