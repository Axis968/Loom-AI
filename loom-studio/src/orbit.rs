//! Project a bundle of filaments in three dimensions. Only an active view ticks.
use iced::widget::image::Handle;
use std::f32::consts::TAU;

#[derive(Default)]
pub(super) struct Motion {
    pub angle: f32,
    pub time: f32,
    pub energy: f32,
    pub last: Option<std::time::Instant>,
    pub frame: Option<Handle>,
}
impl Motion {
    pub fn tick(&mut self, now: std::time::Instant, waiting: bool) {
        let dt = self.last.replace(now).map_or(0.033, |then| {
            now.saturating_duration_since(then).as_secs_f32().min(0.08)
        });
        self.time = (self.time + dt) % (TAU * 10.);
        let target = if waiting { 1. } else { 0. };
        self.energy += (target - self.energy) * (1. - (-6. * dt).exp());
        self.angle = (self.angle + dt * (0.39 + 1.48 * self.energy)) % TAU;
        let size = if waiting { 160 } else { 290 };
        self.frame = Some(Handle::from_rgba(size, size, self.pixels(size, waiting)));
    }

    fn pixels(&self, n: u32, busy: bool) -> Vec<u8> {
        let mut coverage = vec![0.0f32; (n * n) as usize];
        let k = n as f32;
        let e = self.energy;
        let pulse = (self.time * 4.2).sin();
        let radius = k / 185. * (1. + 0.022 * (self.time * 1.6).sin() + 0.055 * e * pulse);
        let (st, ct) = (0.64 + 0.19 * (self.time * 0.9).sin() + 0.20 * e * pulse).sin_cos();
        let (sr, cr) = (self.angle - 0.26).sin_cos();
        let count = if busy { 35 } else { 64 };
        // Reuse trigonometry along the backbone for all filaments.
        let mut spine = Vec::with_capacity(112);
        for i in 0..112 {
            let t = TAU * i as f32 / 112.;
            let (s, c) = t.sin_cos();
            let theta = 3. * t - 0.6;
            let (wave, bend) = theta.sin_cos();
            let (v, u) = (2. * t + self.time * 0.3).sin_cos();
            spine.push((
                s,
                c,
                51. + 5. * wave,
                22. + 6. * (theta + 1.).sin() + e * 3. * pulse,
                20. * bend,
                u,
                v,
            ));
        }
        let mut last = (0.0, 0.0);
        for j in 0..count {
            let (sa, ca) = (TAU * j as f32 / count as f32).sin_cos();
            for (i, &(s, c, base, amp, offset, u, v)) in
                spine.iter().chain(spine.first()).enumerate()
            {
                let r = base + amp * (ca * u - sa * v);
                let z = offset + amp * (sa * u + ca * v);
                let (x, y) = (r * c * cr - r * s * sr, r * c * sr + r * s * cr);
                let xx = k * 0.5 + radius * x;
                let yy = k * 0.5 + radius * (y * ct - z * st);
                if i > 0 {
                    let dx = xx - last.0;
                    let dy = yy - last.1;
                    let len = dx.hypot(dy);
                    let samples = (len * 1.35).ceil().max(1.);
                    let gain = 0.93 * len / samples;
                    for idx in 0..samples as usize {
                        let t = (idx as f32 + 0.5) / samples;
                        let px = last.0 + t * dx;
                        let py = last.1 + t * dy;
                        if px < 0. || px >= k - 1. || py < 0. || py >= k - 1. {
                            continue;
                        }
                        let pos = (py as usize) * (n as usize) + px as usize;
                        let (u, v) = (px.fract(), py.fract());
                        // Accumulate subpixel coverage; each sample illuminates its four neighbours.
                        coverage[pos] += gain * (1. - u) * (1. - v);
                        coverage[pos + 1] += gain * u * (1. - v);
                        coverage[pos + n as usize] += gain * (1. - u) * v;
                        coverage[pos + n as usize + 1] += gain * u * v;
                    }
                }
                last = (xx, yy);
            }
        }
        let mut data = vec![0u8; (n * n * 4) as usize];
        for (i, &weight) in coverage.iter().enumerate() {
            if weight <= 0. {
                continue;
            }
            let light = ((i / n as usize + i % n as usize) as f32 / k - 0.31 + 0.15 * e * pulse)
                .clamp(0., 1.4);
            data[4 * i] = (255. - 31. * (light - 0.65).max(0.)) as u8;
            data[4 * i + 1] = (164. + e * 28. - light * (82. + e * 17.)) as u8;
            data[4 * i + 2] = (42. - light * 16.) as u8;
            data[4 * i + 3] = (255. * (1. - (-1.32 * weight).exp())) as u8;
        }
        data
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_accelerates_and_settles() {
        let mut m = Motion::default();
        let now = std::time::Instant::now();
        m.tick(now, false);
        let start = m.pixels(160, false);
        m.tick(now + std::time::Duration::from_millis(50), false);
        assert_ne!(start, m.pixels(160, false));
        let before = m.angle;
        for i in 2..12 {
            m.tick(now + std::time::Duration::from_millis(i * 50), true);
        }
        assert!(m.angle - before > 0.6 && m.energy > 0.90);
        for i in 12..24 {
            m.tick(now + std::time::Duration::from_millis(i * 50), false);
        }
        assert!(m.energy < 0.05);
    }
}
