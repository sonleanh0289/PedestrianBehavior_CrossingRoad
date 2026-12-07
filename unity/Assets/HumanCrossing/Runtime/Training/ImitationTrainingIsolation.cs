using System;
using HumanCrossing.Player;
using Unity.MLAgents.Demonstrations;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HumanCrossing.Training
{
    /// <summary>Only attached to the separate imitation scene. No VR/manual input during training.</summary>
    [DefaultExecutionOrder(-10000)]
    public sealed class ImitationTrainingIsolation : MonoBehaviour
    {
        private void Awake() { DisableManualControl(gameObject.scene); }
        // LAN and controller components can be auto-installed by sceneLoaded handlers,
        // which run after Awake. Disable those too, before their first Update.
        private void Start() { DisableManualControl(gameObject.scene); }

        public static void DisableManualControl(Scene scene)
        {
            foreach (var component in FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (component == null || component.gameObject.scene != scene) continue;
                string type = component.GetType().Name;
                if (type == "PedestrianFirstPersonView" || type == "PicoControllerTeleop" ||
                    type == "CrossingLanSync" || type == "ExpertDemonstrationCapture" ||
                    type == "RawReplayController" || type == "MultiTrafficModelTest" ||
                    type == "HumanVehicleTestDriver") component.enabled = false;
            }
            foreach (var recorder in FindObjectsByType<DemonstrationRecorder>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (recorder.gameObject.scene == scene) { recorder.Record = false; recorder.enabled = false; }
            foreach (var player in FindObjectsByType<PlayerController>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (player.gameObject.scene == scene) player.SetRoomScaleControl(false);
        }
    }
}
