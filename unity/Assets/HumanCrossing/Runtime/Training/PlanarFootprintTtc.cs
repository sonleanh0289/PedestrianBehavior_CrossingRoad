using System;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Constant-velocity, fixed-yaw 2D rectangle versus pedestrian disc.
    /// This is contact time, not distance/closing-speed or closest-approach time.
    /// No acceleration, future steering, road-route knowledge or target action.
    /// </summary>
    public static class PlanarFootprintTtc
    {
        public static float Calculate(Vector2 carRelativePosition, Vector2 carRelativeVelocity,
            Vector2 carHeading, float width, float length, float radius, float horizon = 10f)
        {
            if (carHeading.sqrMagnitude < 1e-10f || width <= 0 || length <= 0 || radius < 0)
                return float.PositiveInfinity;
            Vector2 forward = carHeading.normalized, right = new Vector2(forward.y, -forward.x);
            Vector2 p = -carRelativePosition, v = -carRelativeVelocity;
            double px = Vector2.Dot(p, right), pz = Vector2.Dot(p, forward);
            double vx = Vector2.Dot(v, right), vz = Vector2.Dot(v, forward);
            double hx = width*.5, hz = length*.5, r = radius;
            double dx = Math.Max(0, Math.Abs(px)-hx), dz = Math.Max(0, Math.Abs(pz)-hz);
            if (dx*dx+dz*dz <= r*r+1e-10) return 0f;
            double best = double.PositiveInfinity;
            // Straight sides of the rounded (rectangle + disc) footprint.
            if (Math.Abs(vx) > 1e-12)
                for (int sign = -1; sign <= 1; sign += 2)
                {
                    double t = (sign*(hx+r)-px)/vx;
                    if (t >= 0 && t <= horizon && Math.Abs(pz+vz*t) <= hz+1e-8) best = Math.Min(best, t);
                }
            if (Math.Abs(vz) > 1e-12)
                for (int sign = -1; sign <= 1; sign += 2)
                {
                    double t = (sign*(hz+r)-pz)/vz;
                    if (t >= 0 && t <= horizon && Math.Abs(px+vx*t) <= hx+1e-8) best = Math.Min(best, t);
                }
            double a = vx*vx+vz*vz;
            if (a > 1e-12)
                for (int sx = -1; sx <= 1; sx += 2)
                    for (int sz = -1; sz <= 1; sz += 2)
                    {
                        double x = px-sx*hx, z = pz-sz*hz;
                        double b = 2*(x*vx+z*vz), c = x*x+z*z-r*r, d = b*b-4*a*c;
                        if (d < -1e-8) continue;
                        double t = (-b-Math.Sqrt(Math.Max(0,d)))/(2*a);
                        if (t >= 0 && t <= horizon) best = Math.Min(best,t);
                    }
            return (float)best;
        }
    }
}
