using System;
using System.Collections;
using System.IO;
using HumanCrossing.UI;
using UnityEngine;

namespace HumanCrossing.Training
{
    internal static class ColorPreviewCaptureBootstrap
    {
        private const string CaptureArgument = "--capture-preview=";

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Initialize()
        {
            string outputPath = ReadCapturePath();
            if (string.IsNullOrWhiteSpace(outputPath))
            {
                return;
            }

            GameObject runnerObject = new GameObject("Color Preview Capture");
            UnityEngine.Object.DontDestroyOnLoad(runnerObject);
            ColorPreviewCaptureRunner runner =
                runnerObject.AddComponent<ColorPreviewCaptureRunner>();
            runner.Configure(outputPath);
        }

        private static string ReadCapturePath()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (arguments[i].StartsWith(
                    CaptureArgument,
                    StringComparison.OrdinalIgnoreCase))
                {
                    return arguments[i]
                        .Substring(CaptureArgument.Length)
                        .Trim('"');
                }

                if (arguments[i].Equals(
                    "--capture-preview",
                    StringComparison.OrdinalIgnoreCase) &&
                    i + 1 < arguments.Length)
                {
                    return arguments[i + 1].Trim('"');
                }
            }

            return null;
        }
    }

    internal sealed class ColorPreviewCaptureRunner : MonoBehaviour
    {
        private const int CaptureWidth = 1280;
        private const int CaptureHeight = 720;
        private const float SceneSettleSeconds = 1.5f;
        private const float WriteTimeoutSeconds = 10f;

        private string outputPath;

        public void Configure(string requestedOutputPath)
        {
            outputPath = Path.GetFullPath(requestedOutputPath);
        }

        private IEnumerator Start()
        {
            DisableHud();
            Cursor.visible = false;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 60;
            Screen.SetResolution(
                CaptureWidth,
                CaptureHeight,
                FullScreenMode.Windowed);

            for (int i = 0; i < 5; i++)
            {
                yield return new WaitForEndOfFrame();
            }

            yield return new WaitForSecondsRealtime(SceneSettleSeconds);

            string directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            if (File.Exists(outputPath))
            {
                File.Delete(outputPath);
            }

            ScreenCapture.CaptureScreenshot(outputPath, 1);
            float deadline = Time.realtimeSinceStartup + WriteTimeoutSeconds;
            while (Time.realtimeSinceStartup < deadline)
            {
                yield return new WaitForEndOfFrame();
                if (File.Exists(outputPath) &&
                    new FileInfo(outputPath).Length > 0)
                {
                    Debug.Log(
                        "HUMAN_CROSSING_COLOR_CAPTURE_SUCCESS " + outputPath);
                    Application.Quit(0);
                    yield break;
                }
            }

            Debug.LogError(
                "HUMAN_CROSSING_COLOR_CAPTURE_FAILED " + outputPath);
            Application.Quit(2);
        }

        private static void DisableHud()
        {
            TrialHud[] huds = UnityEngine.Object.FindObjectsByType<TrialHud>(
                FindObjectsSortMode.None);
            for (int i = 0; i < huds.Length; i++)
            {
                huds[i].enabled = false;
            }
        }
    }
}
