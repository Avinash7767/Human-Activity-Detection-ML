import os
import time

from flask import Flask
from flask import render_template, Response, request, send_from_directory, flash, url_for
from flask import current_app as app
from werkzeug.utils import secure_filename

from src.lstm import ActionClassificationLSTM
from src.video_analyzer import analyse_video, stream_video

try:
    # import some common Detectron2 utilities
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    detectron2_available = True
except ImportError:
    detectron2_available = False
    print("Detectron2 not available. Running in limited mode.")

app = Flask(__name__)
UPLOAD_FOLDER = './'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = "secret key"


start = time.time()
if detectron2_available:
    # obtain detectron2's default config
    cfg = get_cfg()
    # load the pre trained model from Detectron2 model zoo
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    # set confidence threshold for this model
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    # set device to cpu
    cfg.MODEL.DEVICE = "cpu"
    # load model weights
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
    # create the predictor for pose estimation using the config
    pose_detector = DefaultPredictor(cfg)
    model_load_done = time.time()
    print("Detectron model loaded in ", model_load_done - start)
else:
    pose_detector = None
    print("Detectron2 not available, pose detection will be skipped")

# Load pretrained LSTM model from checkpoint file
try:
    lstm_classifier = ActionClassificationLSTM.load_from_checkpoint("models/saved_model.ckpt")
except FileNotFoundError:
    lstm_classifier = ActionClassificationLSTM(34, 50)  # Dummy model
# Set lstm classifier to eval mode and move to CPU
lstm_classifier.eval()
lstm_classifier = lstm_classifier.to('cpu')


class DataObject():
    pass


def checkFileType(f: str):
    return f.split('.')[-1] in ['mp4']


def cleanString(v: str):
    out_str = v
    delm = ['_', '-', '.']
    for d in delm:
        out_str = out_str.split(d)
        out_str = " ".join(out_str)
    return out_str


@app.route('/', methods=['GET'])
def index():
    obj = DataObject
    obj.video = "sample_video.mp4"
    return render_template('index.html', obj=obj)
    

@app.route('/upload', methods=['POST'])
def upload():
    obj = DataObject()
    obj.is_video_display = False
    obj.video = ""
    print("files", request.files)
    if request.method == 'POST' and 'video' in request.files:
        video_file = request.files['video']
        if checkFileType(video_file.filename):
            filename = secure_filename(video_file.filename)
            print("filename", filename)
            # save file to /static/uploads
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            print("filepath", filepath)
            video_file.save(filepath)
            obj.video = filename
            obj.is_video_display = True
            return render_template('/index.html', obj=obj)
        else:
            if video_file.filename:
                msg = f"{video_file.filename} is not a video file"
            else:
                msg = "Please select a video file"
            flash(msg)
        return render_template('index.html', obj=obj)
    return render_template('/index.html', obj=obj)


@app.route('/sample', methods=['POST'])
def sample():
    obj = DataObject()
    obj.is_video_display = True
    obj.video = "sample_video.mp4"
    return render_template('index.html', obj=obj)

@app.route('/files/<filename>')
def get_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/analyzed_files/<filename>')
def get_analyzed_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], "res_{}".format(filename), as_attachment=True)


@app.route('/result_video/<filename>')
def get_result_video(filename):
    result_filename = "res_{}".format(filename)
    return send_from_directory(app.config['UPLOAD_FOLDER'], result_filename, as_attachment=False)


# route definition for video upload for analysis
@app.route('/analyze/<filename>')
def analyze(filename):
    # Check if pose detector is available
    if not detectron2_available:
        def error_response():
            yield "data:Detectron2 not available. Analysis disabled.\n\n"
        return Response(error_response(), mimetype='text/event-stream')
    # invokes method analyse_video with full path
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return Response(analyse_video(pose_detector, lstm_classifier, video_path), mimetype='text/event-stream')


if __name__ == '__main__':
    app.run(debug=True, use_reloader=True)
