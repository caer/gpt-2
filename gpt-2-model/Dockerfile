FROM tensorflow/tensorflow:2.11.0

# Prepare GPT-2 directory.
RUN mkdir /gpt-2
WORKDIR /gpt-2

# Copy in minimum requirements and
# model downloader, to avoid
# rebuilding these layers on code
# changes.
COPY ./requirements.txt .
RUN pip3 install -r requirements.txt
COPY ./download_model.py .
RUN python3 download_model.py 124M
RUN python3 download_model.py 355M
RUN python3 download_model.py 774M
RUN python3 download_model.py 1558M

# Prepare build tools.
RUN apt-get update && apt-get install -y build-essential git

# Install ONNX conversion scripts.
RUN git clone https://github.com/onnx/tensorflow-onnx
WORKDIR /gpt-2/tensorflow-onnx
RUN git checkout v1.13.0
RUN pip3 install -U .
WORKDIR /gpt-2

# Copy in model source scripts.
COPY ./src ./src/