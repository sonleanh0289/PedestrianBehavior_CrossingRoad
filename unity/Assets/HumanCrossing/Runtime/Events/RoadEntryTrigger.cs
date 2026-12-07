using HumanCrossing.Player;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Events
{
    [RequireComponent(typeof(Collider))]
    public sealed class RoadEntryTrigger : MonoBehaviour
    {
        [SerializeField] private TrialManager trialManager;
        private bool hasTriggered;

        private void OnTriggerEnter(Collider other)
        {
            if (hasTriggered || other.GetComponent<PlayerController>() == null)
            {
                return;
            }

            hasTriggered = true;
            trialManager.ReportCrossingStarted();
        }

        public void ResetForTrial()
        {
            hasTriggered = false;
        }

        public void Configure(TrialManager manager)
        {
            trialManager = manager;
        }
    }
}
