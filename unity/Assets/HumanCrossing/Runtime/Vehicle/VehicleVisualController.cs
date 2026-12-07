using UnityEngine;

namespace HumanCrossing.Vehicle
{
    /// <summary>Mesh wheel pivots and emissive brake lamps; no additional physics.</summary>
    public sealed class VehicleVisualController : MonoBehaviour
    {
        [SerializeField] private Transform[] wheels;
        [SerializeField] private float[] radii;
        [SerializeField] private Renderer[] brakeLamps;
        private VehicleController vehicle;
        private MaterialPropertyBlock properties;
        private Quaternion[] originalWheelRotations;
        private float[] wheelSpin;
        public void Configure(Transform[] pivots, float[] wheelRadii, Renderer[] lamps)
        { wheels = pivots; radii = wheelRadii; brakeLamps = lamps; }
        private void Awake()
        {
            vehicle = GetComponent<VehicleController>(); properties = new MaterialPropertyBlock();
            if (wheels == null) return;
            originalWheelRotations = new Quaternion[wheels.Length]; wheelSpin = new float[wheels.Length];
            for (int i = 0; i < wheels.Length; i++)
                if (wheels[i] != null) originalWheelRotations[i] = wheels[i].localRotation;
        }
        private void LateUpdate()
        {
            if (vehicle == null) return;
            if (wheels != null)
                for (int i = 0; i < wheels.Length; i++)
                    if (wheels[i] != null)
                    {
                        float radius = radii != null && i < radii.Length ? radii[i] : .35f;
                        wheelSpin[i] = Mathf.Repeat(wheelSpin[i] - vehicle.SpeedMps /
                            Mathf.Max(.1f, radius) * Mathf.Rad2Deg * Time.deltaTime, 360f);
                        bool front = wheels[i].name.IndexOf("front", System.StringComparison.OrdinalIgnoreCase) >= 0;
                        wheels[i].localRotation = originalWheelRotations[i] *
                            Quaternion.AngleAxis(front ? vehicle.SteeringAngle : 0f, Vector3.up) *
                            Quaternion.AngleAxis(wheelSpin[i], Vector3.right);
                    }
            if (brakeLamps == null) return;
            Color color = vehicle.IsBraking || vehicle.MotionState == VehicleMotionState.Stopped
                ? new Color(1f, 0.015f, 0.01f) * 2f : new Color(0.12f, 0.005f, 0.002f);
            properties.SetColor("_EmissionColor", color);
            foreach (Renderer lamp in brakeLamps) if (lamp != null) lamp.SetPropertyBlock(properties);
        }
    }
}
