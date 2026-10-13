# Imagem de desenvolvimento: ROS 2 Humble (Ubuntu 22.04) + ferramentas de visão.
#
# O QUE É UM DOCKERFILE?
#   Uma "receita" para montar uma imagem (um sistema pronto, congelado).
#   Cada linha FROM / RUN / ENV vira uma camada. O Docker guarda as camadas em
#   cache: se você mudar só o final do arquivo, o começo não é refeito.
#   A partir da imagem, o Docker cria CONTÊINERES (instâncias em execução).

# Ponto de partida: imagem oficial da OSRF com ROS 2 Humble + RViz + rqt.
FROM osrf/ros:humble-desktop

# Evita perguntas interativas do apt durante o build.
ENV DEBIAN_FRONTEND=noninteractive

# Pacotes usados pelo projeto.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-cv-bridge \
        ros-humble-image-transport \
        ros-humble-tf2-ros \
        ros-humble-camera-calibration \
        ros-humble-rqt-image-view \
        ros-humble-rqt-reconfigure \
        ros-humble-rqt-plot \
        ros-humble-rqt-graph \
        ros-humble-turtlesim \
        python3-opencv \
        python3-yaml \
        python3-pytest \
        python3-pip \
        python3-colcon-common-extensions \
        v4l-utils \
        sudo git nano \
    && rm -rf /var/lib/apt/lists/*

# Usuário comum com o MESMO UID/GID do seu usuário no Ubuntu (veja `id -u`).
# Sem isso, os arquivos criados dentro do contêiner na pasta compartilhada
# ficariam com dono "root" no seu PC.
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && usermod -aG video ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME}

# Todo terminal novo já carrega o ROS e, se existir, o workspace compilado.
RUN echo 'source /opt/ros/humble/setup.bash' >> /home/${USERNAME}/.bashrc \
    && echo 'if [ -f ~/ros2_ws/install/setup.bash ]; then source ~/ros2_ws/install/setup.bash; fi' >> /home/${USERNAME}/.bashrc \
    && echo 'cd ~/ros2_ws' >> /home/${USERNAME}/.bashrc

USER ${USERNAME}
WORKDIR /home/${USERNAME}/ros2_ws
CMD ["bash"]
