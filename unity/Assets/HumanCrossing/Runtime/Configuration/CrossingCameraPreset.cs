using UnityEngine;

namespace HumanCrossing.Configuration
{
    [CreateAssetMenu(
        fileName = "CrossingCameraPreset",
        menuName = "Human Crossing/Camera Preset")]
    public sealed class CrossingCameraPreset : ScriptableObject
    {
        [SerializeField] private Vector3 position = new Vector3(4f, 16f, -18f);
        [SerializeField] private Vector3 lookAt = new Vector3(0f, 0f, 12f);
        [SerializeField, Range(20f, 90f)] private float fieldOfView = 52f;

        public Vector3 Position { get { return position; } }
        public Vector3 LookAt { get { return lookAt; } }
        public float FieldOfView { get { return fieldOfView; } }

        public void Configure(Vector3 newPosition, Vector3 newLookAt, float newFieldOfView)
        {
            position = newPosition;
            lookAt = newLookAt;
            fieldOfView = Mathf.Clamp(newFieldOfView, 20f, 90f);
        }

        public void Apply(Camera targetCamera)
        {
            targetCamera.transform.position = position;
            targetCamera.transform.rotation =
                Quaternion.LookRotation((lookAt - position).normalized, Vector3.up);
            targetCamera.fieldOfView = fieldOfView;
            targetCamera.orthographic = false;
        }
    }
}
