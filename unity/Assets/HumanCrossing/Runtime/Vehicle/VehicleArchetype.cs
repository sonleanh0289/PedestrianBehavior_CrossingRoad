using System;
using UnityEngine;

namespace HumanCrossing.Vehicle
{
    public enum VehicleArchetype
    {
        Sedan = 0,
        Suv = 1,
        Truck = 2,
        ContainerTruck = 3
    }

    [Serializable]
    public struct VehicleDimensions
    {
        public float width;
        public float height;
        public float length;

        public VehicleDimensions(float widthM, float heightM, float lengthM)
        {
            width = widthM;
            height = heightM;
            length = lengthM;
        }

        public Vector3 ToVector3()
        {
            return new Vector3(width, height, length);
        }
    }

    public static class VehicleArchetypeCatalog
    {
        public const int ArchetypeCount = 4;

        public static VehicleDimensions GetDimensions(
            VehicleArchetype archetype)
        {
            switch (archetype)
            {
                case VehicleArchetype.Suv:
                    return new VehicleDimensions(2f, 1.8f, 4.8f);
                case VehicleArchetype.Truck:
                    return new VehicleDimensions(2.35f, 3.2f, 7.2f);
                case VehicleArchetype.ContainerTruck:
                    return new VehicleDimensions(2.5f, 3.8f, 12f);
                default:
                    return new VehicleDimensions(1.8f, 1.45f, 4.4f);
            }
        }

        public static string ToLogValue(this VehicleArchetype archetype)
        {
            switch (archetype)
            {
                case VehicleArchetype.Suv:
                    return "suv";
                case VehicleArchetype.Truck:
                    return "truck";
                case VehicleArchetype.ContainerTruck:
                    return "container_truck";
                default:
                    return "sedan";
            }
        }
    }
}
