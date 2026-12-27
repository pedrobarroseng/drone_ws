# drone_ws

Workspace ROS 2 Humble para detecção de bases de pouso de drones utilizando webcam, câmera estéreo Stereolabs ZED ou OAK4-S.

## Estrutura do repositório

- `src/base_landing_vision/`: pacote ROS 2 em Python com detecção por ArUco + PnP (`aruco_node`) e por cor/forma (`color_base_node`), nó de avaliação de profundidade (`depth_eval_node`), utilitários de calibração/HSV e testes unitários (`pytest`).
- `docker/` e `docker-compose.yml`: ambiente Docker configurado com ROS 2 Humble (`drone_vision:humble`).
- `calib/` e `calib_imgs/`: arquivos e imagens de calibração de câmera.

## Execução com Docker

Na raiz do repositório:

```bash
xhost +local:
docker compose build
docker compose up -d
docker compose exec ros bash
```

Dentro do container, para compilar o pacote:

```bash
colcon build --symlink-install --packages-select base_landing_vision
source install/setup.bash
```

*(Caso o host não possua `/dev/video0`, ajuste ou comente o mapeamento de dispositivo em `docker-compose.yml`.)*

## Documentação completa

Os detalhes de arquitetura, tópicos, parâmetros, launch files (`webcam.launch.py`, `zed.launch.py`, `generic_camera.launch.py`), calibração e testes estão no guia do pacote:

- [src/base_landing_vision/README.md](src/base_landing_vision/README.md)
