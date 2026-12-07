using HumanCrossing.Scenarios;
using HumanCrossing.Player;
using HumanCrossing.Trials;
using HumanCrossing.Training;
using HumanCrossing.Vehicle;
using HumanCrossing.Networking;
using UnityEngine;
using UnityEngine.InputSystem;

namespace HumanCrossing.UI
{
    public sealed class TrialHud : MonoBehaviour
    {
        [SerializeField] private TrialManager trialManager;
        [SerializeField] private ScenarioManager scenarioManager;
        [SerializeField] private PlayerController player;
        [SerializeField] private CrossingRewardBase reward;
        [SerializeField] private PedestrianAgent agent;
        [SerializeField] private ExpertDemonstrationCapture demoCapture;

        private GUIStyle panelStyle;
        private GUIStyle titleStyle;
        private GUIStyle bodyStyle;

        public void Configure(
            TrialManager newTrialManager,
            ScenarioManager newScenarioManager,
            PlayerController newPlayer,
            CrossingRewardBase newReward = null,
            PedestrianAgent newAgent = null,
            ExpertDemonstrationCapture newDemoCapture = null)
        {
            trialManager = newTrialManager;
            scenarioManager = newScenarioManager;
            player = newPlayer;
            reward = newReward;
            agent = newAgent;
            demoCapture = newDemoCapture;
        }

        private void OnGUI()
        {
            if (trialManager == null || scenarioManager == null)
            {
                return;
            }

            EnsureStyles();

            GUILayout.BeginArea(
                new Rect(18f, 18f, 420f, 445f),
                GUIContent.none,
                panelStyle);
            GUILayout.Label("HUMAN CROSSING TEST", titleStyle);
            GUILayout.Space(6f);
            GUILayout.Label("State: " + trialManager.State, bodyStyle);
            if (player != null)
            {
                string backwardSuffix = player.IsMovingBackward
                    ? " (Backward)"
                    : string.Empty;
                GUILayout.Label(
                    "Velocity action: " +
                    player.CurrentVelocityCommand.x.ToString("0.00") + ", " +
                    player.CurrentVelocityCommand.y.ToString("0.00") +
                    backwardSuffix,
                    bodyStyle);
                GUILayout.Label(
                    "Desired m/s: " +
                    player.DesiredPlanarVelocity.x.ToString("0.00") + ", " +
                    player.DesiredPlanarVelocity.z.ToString("0.00"),
                    bodyStyle);
            }
            CrossingLanSync sync = player != null ? player.GetComponent<CrossingLanSync>() : null;
            if (sync != null && sync.DesktopActive)
            {
                GUILayout.Label("Reward (headset): " + sync.RemoteReward.ToString("0.000"), bodyStyle);
            }
            else if (reward != null)
            {
                GUILayout.Label(
                    "Reward: " +
                    reward.CurrentEpisodeReward.ToString("0.000"),
                    bodyStyle);
            }

            ScenarioSample sample = scenarioManager.ActiveSample;
            GUILayout.Label("Traffic: " + scenarioManager.Vehicles.Count + " vehicles | " + scenarioManager.EntryRoute, bodyStyle);
            GUILayout.Label(
                "Vehicle #" + scenarioManager.ActiveVehicleIndex,
                bodyStyle);
            GUILayout.Label(
                "Type: " + sample.vehicleArchetype.ToLogValue(),
                bodyStyle);
            GUILayout.Label(
                "Size: " + sample.vehicleDimensions.width.ToString("0.00") +
                " x " + sample.vehicleDimensions.height.ToString("0.00") +
                " x " + sample.vehicleDimensions.length.ToString("0.00") +
                " m", bodyStyle);
            GUILayout.Label(
                "Vehicle: " + (sample.vehicleSpeedMps * 3.6f).ToString("0.0") +
                " km/h initial", bodyStyle);
            VehicleController activeVehicle = scenarioManager.ActiveVehicle;
            if (activeVehicle != null)
            {
                GUILayout.Label(
                    "Response: " +
                    activeVehicle.ResponseProfile.ToLogValue() + " · " +
                    activeVehicle.MotionState.ToLogValue(),
                    bodyStyle);
                GUILayout.Label(
                    "Current / target: " +
                    (activeVehicle.SpeedMps * 3.6f).ToString("0.0") + " / " +
                    (activeVehicle.TargetSpeedMps * 3.6f).ToString("0.0") +
                    " km/h",
                    bodyStyle);
            }
            GUILayout.Label(
                "Spawn distance: " + sample.spawnDistance.ToString("0.0") + " m",
                bodyStyle);
            GUILayout.Label("Seed: " + sample.randomSeed, bodyStyle);
            GUILayout.Label(
                "ETA to crossing: " +
                sample.estimatedArrivalSeconds.ToString("0.00") + " s",
                bodyStyle);
            if (demoCapture != null)
            {
                string captureState = demoCapture.RecordingActive
                    ? "RECORDING"
                    : demoCapture.CaptureRequested ? "ARMED" : "OFF";
                GUILayout.Label(
                    "Demo: " + captureState + " · " +
                    demoCapture.AcceptedTrialCount + "/" +
                    demoCapture.TargetTrialCount + " accepted · " +
                    demoCapture.RejectedTrialCount + " rejected",
                    bodyStyle);
            }
            GUILayout.Space(8f);
            GUILayout.Label(
                "Joystick: " + (Joystick.current != null
                    ? Joystick.current.displayName
                    : "not connected"),
                bodyStyle);
            GUILayout.Label(
                "Stick move · B5 run · B6 demo · B8 reset",
                bodyStyle);
            GUILayout.EndArea();
        }

        private void EnsureStyles()
        {
            if (panelStyle != null)
            {
                return;
            }

            Texture2D background = new Texture2D(1, 1);
            background.SetPixel(0, 0, new Color(0.03f, 0.05f, 0.08f, 0.88f));
            background.Apply();

            panelStyle = new GUIStyle(GUI.skin.box);
            panelStyle.normal.background = background;
            panelStyle.padding = new RectOffset(16, 16, 14, 14);

            titleStyle = new GUIStyle(GUI.skin.label);
            titleStyle.fontSize = 18;
            titleStyle.fontStyle = FontStyle.Bold;
            titleStyle.normal.textColor = new Color(0.35f, 0.9f, 1f);

            bodyStyle = new GUIStyle(GUI.skin.label);
            bodyStyle.fontSize = 14;
            bodyStyle.normal.textColor = Color.white;
        }
    }
}
