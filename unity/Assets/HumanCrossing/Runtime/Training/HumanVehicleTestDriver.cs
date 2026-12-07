using System;
using System.Globalization;
using System.IO;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using HumanCrossing.Vehicle;
using UnityEngine;
using UnityEngine.InputSystem;

namespace HumanCrossing.Training
{
    /// <summary>Human car control in the isolated inference test; optional steering, no reverse.</summary>
    [DefaultExecutionOrder(-150)]
    [RequireComponent(typeof(MultiTrafficModelTest))]
    public sealed class HumanVehicleTestDriver : MonoBehaviour
    {
        [SerializeField] private ScenarioManager scenario;
        [SerializeField] private TrialManager trial;
        [SerializeField] private PlayerController pedestrian;
        [SerializeField, Min(1f)] private float maximumSpeedKmh = 80f;
        [SerializeField] private bool allowVehicleReplacement;
        [SerializeField] private bool allowSteering;
        private MultiTrafficModelTest mode;
        private StreamWriter writer;
        private string writerSession;
        private int vehicleIndex;
        private float throttle, brake, steering;
        private bool emergency, externalInput;
        public VehicleController ControlledVehicle { get; private set; }
        public float MaximumSpeedKmh => maximumSpeedKmh;
        public bool AllowSteering => allowSteering;

        private void Awake()
        {
            mode = GetComponent<MultiTrafficModelTest>();
            if (scenario == null) scenario = FindAnyObjectByType<ScenarioManager>();
            if (trial == null) trial = FindAnyObjectByType<TrialManager>();
            if (pedestrian == null) pedestrian = FindAnyObjectByType<PlayerController>();
        }

        private void OnEnable()
        {
            if (scenario != null) scenario.VehicleSpawned += VehicleSpawned;
            if (mode != null) mode.SessionEnded += CloseLog;
        }

        private void VehicleSpawned(ScenarioSample sample, int index)
        {
            if (mode == null || !mode.Running || !mode.Report.human_drives_vehicle) return;
            var item = scenario.GetVehicle(index);
            if (item == null || item.Vehicle == null) return;
            ControlledVehicle = item.Vehicle;
            vehicleIndex = index;
            // Use the session snapshot, not a possibly edited Inspector value mid-run.
            ControlledVehicle.SetManualControl(true, mode.Report.human_driver_maximum_kmh / 3.6f, mode.Report.manual_steering_enabled);
            EnsureLog();
        }

        // Optional automation/device adapter; keyboard is used unless this is explicitly called.
        public void SetExternalInput(float gas, float braking, bool emergencyBraking, float steeringInput = 0f)
        {
            externalInput = true;
            throttle = ManualVehicleSpeedControl.Axis(gas);
            brake = ManualVehicleSpeedControl.Axis(braking);
            emergency = emergencyBraking;
            steering = ManualVehicleSteeringControl.Axis(steeringInput);
        }

        public void UseKeyboard() { externalInput = false; throttle = brake = steering = 0f; emergency = false; }

        private void Update()
        {
            var keyboard = Keyboard.current;
            if (Application.isFocused && keyboard != null && keyboard.cKey.wasPressedThisFrame)
                ReplaceCurrentVehicle();
        }

        public bool ReplaceCurrentVehicle()
        {
            if (!allowVehicleReplacement || !isActiveAndEnabled || mode == null || !mode.Running ||
                !mode.Report.human_drives_vehicle || trial == null || trial.State != TrialState.Running ||
                scenario == null || !scenario.ReplaceSingleTestVehicle()) return false;
            FindAnyObjectByType<HumanCrossing.Logging.DataManager>()?.RecordEvent("human_vehicle_replaced");
            return true;
        }

        private void FixedUpdate()
        {
            if (mode == null || !mode.Running || !mode.Report.human_drives_vehicle)
            { CloseLog(); return; }
            if (ControlledVehicle == null || trial.State != TrialState.Running) return;
            if (!externalInput)
            {
                var keyboard = Keyboard.current;
                throttle = Application.isFocused && keyboard != null && keyboard.wKey.isPressed ? 1f : 0f;
                brake = !Application.isFocused || keyboard == null || keyboard.sKey.isPressed ? 1f : 0f;
                emergency = keyboard != null && Application.isFocused && keyboard.spaceKey.isPressed;
                steering = Application.isFocused && keyboard != null
                    ? (keyboard.dKey.isPressed ? 1f : 0f)-(keyboard.aKey.isPressed ? 1f : 0f) : 0f;
            }
            float appliedSteering = mode.Report.manual_steering_enabled ? steering : 0f;
            ControlledVehicle.SetManualInput(throttle, brake, emergency, appliedSteering);
            EnsureLog();
            float distance = pedestrian != null ? Vector3.Distance(ControlledVehicle.transform.position, pedestrian.transform.position) : 0f;
            writer.WriteLine(string.Join(",", trial.CurrentContext.trialId, F(trial.ElapsedSeconds), vehicleIndex,
                F(throttle), F(brake), emergency ? "true" : "false", F(ControlledVehicle.SpeedMps),
                F(ControlledVehicle.TargetSpeedMps), F(ControlledVehicle.transform.position.x),
                F(ControlledVehicle.transform.position.z), F(distance), externalInput ? "external" : "keyboard",
                F(appliedSteering), F(ControlledVehicle.SteeringAngle), F(ControlledVehicle.GetComponent<Rigidbody>().rotation.eulerAngles.y),
                F(ControlledVehicle.Velocity.x), F(ControlledVehicle.Velocity.z)));
        }

        private void EnsureLog()
        {
            if (writer != null && writerSession == mode.OutputPath) return;
            CloseLog();
            writerSession = mode.OutputPath;
            string path = Path.Combine(Path.GetDirectoryName(writerSession), "vehicle_input.csv");
            writer = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read)) { AutoFlush = true };
            writer.WriteLine("trial_id,elapsed_seconds,vehicle_index,throttle,brake,emergency_brake,speed_mps,target_speed_mps,position_x,position_z,distance_to_agent_m,input_source,steering_input,steering_angle_deg,vehicle_yaw_deg,velocity_x_mps,velocity_z_mps");
        }

        private static string F(float value) => value.ToString("G9", CultureInfo.InvariantCulture);
        private void CloseLog() { writer?.Dispose(); writer = null; }

        private void OnDisable()
        {
            if (scenario != null) scenario.VehicleSpawned -= VehicleSpawned;
            if (mode != null) mode.SessionEnded -= CloseLog;
            if (ControlledVehicle != null) ControlledVehicle.SetManualInput(0f, 1f, true);
            if (mode != null && mode.Running && mode.Report.human_drives_vehicle) mode.StopRun();
            CloseLog();
        }

        public void DrawHud()
        {
            GUILayout.Label("YOU drive the car; the MODEL controls the pedestrian.\nW: throttle | S: brake | Space: emergency brake\nRelease pedals: coast | R: reset trial");
            if (mode != null && (mode.Running ? mode.Report.manual_steering_enabled : allowSteering))
                GUILayout.Label("A / D: steer LEFT / RIGHT relative to the car");
            if (allowVehicleReplacement)
            {
                bool wasEnabled = GUI.enabled;
                GUI.enabled = wasEnabled && mode != null && mode.Running;
                if (GUILayout.Button("C - Replace car (keep agent / trial)")) ReplaceCurrentVehicle();
                GUI.enabled = wasEnabled;
            }
            GUILayout.Label(ControlledVehicle != null ? "Car #" + vehicleIndex + " | " +
                (ControlledVehicle.SpeedMps * 3.6f).ToString("0.0") + " km/h | gas " + throttle.ToString("0.0") + " brake " + brake.ToString("0.0")
                : "Click Start, then focus Game view to drive");
        }
    }
}
