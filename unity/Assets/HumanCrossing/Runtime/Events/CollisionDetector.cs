using HumanCrossing.Trials;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Events
{
    public sealed class CollisionDetector : MonoBehaviour
    {
        [SerializeField] private TrialManager trialManager;

        private void OnTriggerEnter(Collider other)
        {
            if (other.GetComponentInParent<VehicleController>() != null)
            {
                trialManager.ReportCollision();
            }
        }

        public void Configure(TrialManager manager)
        {
            trialManager = manager;
        }
    }
}
