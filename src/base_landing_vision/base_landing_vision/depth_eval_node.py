"""
Nó ROS 2: executa o PROTOCOLO DE MEDIÇÃO do relatório (Seção 5.2).

  - Coloque a base a uma distância medida com trena (ex.: 0,5 m).
  - Ajuste a verdade de campo:   ros2 param set /depth_eval ground_truth_m 0.5
  - Dispare a coleta:            ros2 service call /depth_eval/capture std_srvs/srv/Trigger
  - O nó junta N amostras (padrão 30), calcula média, desvio padrão, erro e RMSE,
    e acrescenta uma linha no CSV de resumo + todas as amostras no CSV bruto.
  - Repita para 1, 2, 3, 5 m...  e depois para a outra câmera (troque 'label').

Grandezas registradas por amostra:
    pnp_z       z da pose PnP (profundidade ao longo do eixo óptico)
    pnp_dist    ||t|| (distância euclidiana até o centro do marcador)
    stereo_z    z pela profundidade estéreo (se houver)
    latency_ms  agora - stamp da imagem (latência até a detecção)

ATENÇÃO À VERDADE DE CAMPO: meça da ORIGEM do referencial óptico (centro
óptico da lente; na ZED é a câmera ESQUERDA) até o plano do marcador, com o
marcador perpendicular ao eixo óptico. Se medir da carcaça, anote o offset.
"""
import csv
import datetime as dt
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64
from std_srvs.srv import Trigger


class DepthEvalNode(Node):
    def __init__(self):
        super().__init__("depth_eval")
        self.declare_parameter("ground_truth_m", 1.0)
        self.declare_parameter("n_samples", 30)
        self.declare_parameter("label", "webcam")           # ex.: webcam, zed, oak
        self.declare_parameter("method", "aruco")
        self.declare_parameter("output_dir", os.path.expanduser("~/base_landing_results"))
        self.declare_parameter("stereo_max_age_s", 0.2)

        self.create_subscription(PoseStamped, "target_pose", self._on_pose, 10)
        self.create_subscription(Float64, "target_depth_stereo", self._on_stereo, 10)
        self.create_subscription(Float64, "latency_ms", self._on_latency, 10)
        self.create_service(Trigger, "~/capture", self._on_capture)

        self._collecting = False
        self._samples = []
        self._last_stereo = None
        self._last_stereo_t = None
        self._last_latency = float("nan")
        self.get_logger().info("Pronto. Chame o serviço ~/capture para coletar amostras.")

    # -------------------------------------------------------------- callbacks
    def _on_stereo(self, msg):
        self._last_stereo = msg.data
        self._last_stereo_t = self.get_clock().now()

    def _on_latency(self, msg):
        self._last_latency = msg.data

    def _on_capture(self, _req, resp):
        if self._collecting:
            resp.success = False
            resp.message = "Já existe uma coleta em andamento."
            return resp
        self._samples = []
        self._collecting = True
        gt = self.get_parameter("ground_truth_m").value
        n = self.get_parameter("n_samples").value
        resp.success = True
        resp.message = f"Coletando {n} amostras com verdade de campo = {gt} m"
        self.get_logger().info(resp.message)
        return resp

    def _on_pose(self, msg: PoseStamped):
        if not self._collecting:
            return
        p = msg.pose.position
        stereo = float("nan")
        if self._last_stereo is not None:
            age = (self.get_clock().now() - self._last_stereo_t).nanoseconds / 1e9
            if age <= self.get_parameter("stereo_max_age_s").value:
                stereo = self._last_stereo
        self._samples.append({
            "t": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "pnp_x": p.x, "pnp_y": p.y, "pnp_z": p.z,
            "pnp_dist": math.sqrt(p.x ** 2 + p.y ** 2 + p.z ** 2),
            "stereo_z": stereo, "latency_ms": self._last_latency,
        })
        if len(self._samples) >= self.get_parameter("n_samples").value:
            self._collecting = False
            self._finish()

    # -------------------------------------------------------------- resultados
    def _finish(self):
        gt = float(self.get_parameter("ground_truth_m").value)
        label = self.get_parameter("label").value
        method = self.get_parameter("method").value
        outdir = self.get_parameter("output_dir").value
        os.makedirs(outdir, exist_ok=True)
        stamp = dt.datetime.now().isoformat(timespec="seconds")

        def stats(key):
            a = np.array([s[key] for s in self._samples], dtype=float)
            a = a[np.isfinite(a)]
            if a.size == 0:
                return dict(n=0, mean=float("nan"), std=float("nan"), err=float("nan"), rmse=float("nan"))
            return dict(n=int(a.size), mean=float(a.mean()),
                        std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                        err=float(a.mean() - gt), rmse=float(np.sqrt(np.mean((a - gt) ** 2))))

        z = stats("pnp_z")
        st = stats("stereo_z")
        lat = np.array([s["latency_ms"] for s in self._samples], dtype=float)
        lat = lat[np.isfinite(lat)]

        row = {
            "timestamp": stamp, "label": label, "method": method, "ground_truth_m": gt,
            "n": z["n"], "pnp_z_mean": z["mean"], "pnp_z_std": z["std"],
            "pnp_z_err": z["err"], "pnp_z_rmse": z["rmse"],
            "pnp_z_err_pct": 100 * z["err"] / gt if gt else float("nan"),
            "stereo_n": st["n"], "stereo_z_mean": st["mean"], "stereo_z_std": st["std"],
            "stereo_z_err": st["err"], "stereo_z_rmse": st["rmse"],
            "latency_ms_mean": float(lat.mean()) if lat.size else float("nan"),
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else float("nan"),
        }
        summary = os.path.join(outdir, "resumo.csv")
        new = not os.path.exists(summary)
        with open(summary, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

        raw = os.path.join(outdir, f"amostras_{label}_{method}_{gt:.2f}m_{stamp.replace(':', '')}.csv")
        with open(raw, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self._samples[0]))
            w.writeheader()
            w.writerows(self._samples)

        self.get_logger().info(
            f"[{label}/{method}] GT={gt:.3f} m | PnP z = {z['mean']:.4f} ± {z['std']:.4f} m "
            f"(erro {z['err']*1000:+.1f} mm) | estéreo z = {st['mean']:.4f} ± {st['std']:.4f} m "
            f"| latência média {row['latency_ms_mean']:.1f} ms  -> {summary}")


def main(args=None):
    rclpy.init(args=args)
    node = DepthEvalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
