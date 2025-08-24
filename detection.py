# import jetson.inference
# import jetson.utils
import jetson_inference
import jetson_utils
from jetson_utils import saveImage
import os
import datetime
# import cv2
import argparse
import sys
import ftplib

server = '192.168.1.xxx'  # Địa chỉ IP hoặc tên miền của server FTP
username = 'TestFtp'
password = 'TestFtp'
myFTP = ftplib.FTP(server, username, password)

timeCurrent = datetime.datetime.now()
year = str(timeCurrent.year)
month = str(timeCurrent.month)
day = str(timeCurrent.day)
arrFile = []

out_folder = os.path.join('res', year, month, day)
if not os.path.exists(out_folder):
    os.makedirs(out_folder)

def checkInter(obj):
    res = False
    for ele in people_detections:
        if ele.ClassID == 4:
            if (
                obj.Left < ele.Right and
                obj.Right > ele.Left and
                obj.Top < ele.Bottom and
                obj.Bottom > ele.Top
            ):
                res = True
    return res

def saveImgToDisk(arr):
    # name = timeCurrent.strftime("%H%M%S")
    for i, ele in enumerate(arr):
        name = os.path.join(out_folder, timeCurrent.strftime("%H_%M_%S") + "_" + str(i) + ".jpg")
        arrFile.append(name)
        saveImage(name, ele)
        # saveImage("res/io" + str(i) + ".jpg", ele)

def sendImg(img):
    file = ''

# python3 detect_hardhat_jetson.py 
# --model=model/hardhat.onnx 
# --labels=model/labels.txt
# --input-blob=input_0 
# --output-cvg=scores 
# --output-bbox=boxes 
# test1.mp4
# --threshold=0.65

# Phân tích dòng lệnh
parser = argparse.ArgumentParser(description="Locate objects in a live camera stream using an object detection DNN.", 
                                 formatter_class=argparse.RawTextHelpFormatter, epilog=jetson_inference.detectNet.Usage() +
                                 jetson_utils.videoSource.Usage() + jetson_utils.videoOutput.Usage() + jetson_utils.logUsage())

parser.add_argument("input", type=str, default="", nargs='?', help="URI of the input stream")
parser.add_argument("output", type=str, default="", nargs='?', help="URI of the output stream")
parser.add_argument("--network", type=str, default="ssd-mobilenet-v2", help="pre-trained model to load (see below for options)")
parser.add_argument("--overlay", type=str, default="box,labels,conf", help="detection overlay flags (e.g. --overlay=box,labels,conf)\nvalid combinations are:  'box', 'labels', 'conf', 'none'")
parser.add_argument("--threshold", type=float, default=0.5, help="minimum detection threshold to use") 

is_headless = ["--headless"] if sys.argv[0].find('console.py') != -1 else [""]

try:
	args = parser.parse_known_args()[0]
except:
	print("")
	parser.print_help()
	sys.exit(0)
argv = sys.argv

input = jetson_utils.videoSource(args.input, argv)
output = jetson_utils.videoOutput(args.output, argv)

# Khởi tạo mô hình nhận diện người
person_net = jetson_inference.detectNet("ssd-mobilenet-v2", sys.argv, args.threshold)

# Khởi tạo mô hình nhận diện đội mũ bảo hiểm
helmet_net = jetson_inference.detectNet(argv=["--model=real-time-hardhat/model/hardhat.onnx", "--labels=real-time-hardhat/model/labels.txt", "--input-blob=input_0", "--output-cvg=scores", "--output-bbox=boxes"], threshold=0.5) # Thay "your_helmet_model" bằng đường dẫn và tên model của bạn

# Mở camera
# camera = jetson.utils.videoSource("csi://0")  # Chọn camera CSI hoặc thay đổi theo camera bạn đang sử dụng

arr = []

while True:
    # Lấy hình ảnh từ camera
    img = input.Capture()

    # Nhận diện người
    people_detections = person_net.Detect(img, overlay='None')
    jetson_utils.cudaDeviceSynchronize()

    # Kiểm tra mỗi đối tượng người
    for person_detection in people_detections:
        #print('person_detection', person_detection)
        if person_detection.ClassID == 1:  # Kiểm tra nếu là người (ClassID có thể phải điều chỉnh tùy thuộc vào model bạn sử dụng)
            # Check đi xe máy
            chk = checkInter(person_detection)
            # if chk:
            # Kiểm tra mũ bảo hiểm
            helmet_detections = helmet_net.Detect(img)

            for ind, helmet_detection in enumerate(helmet_detections):
                # Kiểm tra xem mũ bảo hiểm có liên quan đến người không
                # if abs(helmet_detection.Center[0] - person_detection.Center[0]) < person_detection.Width / 2 and \
                #     abs(helmet_detection.Center[1] - person_detection.Center[1]) < person_detection.Height / 2:
                if helmet_detection.ClassID == 1:
                    print("Người không đội mũ bảo hiểm")

                    # Nếu là người đi xe máy mới lưu ảnh
                    if chk:
                        arr.append(img)
                    # cuda_mem = jetson_utils.cudaToNumpy(img)
                    # saveImage("res/io" + str(ind) + ".jpg", img)
                #else:
                    #print("Ngơời đội mũ bảo hiểm")
                #else:
                    #print("Người đội mũ bảo hiểm")
                    # arr.append(img)
                    # person_img = jetson.utils.cudaToNumpy(img)
                    # person_img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                    # person_img_path = "res/person_on_scooter" + str(ind) + ".jpg"
                    # cv2.imwrite(person_img_path, img)

    # Hiển thị hình ảnh với khung giới hạn
    # jetson.utils.cudaDeviceSynchronize()
    # jetson.utils.cudaOverlay(img)

    # Hiển thị hình ảnh lên màn hình
    # jetson.utils.glDisplay()

    # Kiểm tra phím nhấn để thoát chương trình
    # if jetson.utils.glDisplayIsOpen():
    #     key = jetson.utils.getKey()
    #     if key == ord('Q') or key == ord('q'):
    #         break

    # Lưu ảnh vào ổ cứng           
    saveImgToDisk(arr)
        
    # render image
    output.Render(img)

    # update the title bar
    output.SetStatus("{:s} | Network {:.0f} FPS".format("Detection Helmet", person_net.GetNetworkFPS()))
    
    # print out performance info
    person_net.PrintProfilerTimes()

    # exit on input/output EOS
    if not input.IsStreaming() or not output.IsStreaming():
        break

# # Phân tích dòng lệnh
# # parser = argparse.ArgumentParser(description="Locate objects in a live camera stream using an object detection DNN.", 
# #                                  formatter_class=argparse.RawTextHelpFormatter, epilog=jetson.inference.detectNet.Usage() +
# #                                  jetson.utils.videoSource.Usage() + jetson.utils.videoOutput.Usage() + jetson.utils.logUsage())

# # parser.add_argument("input_URI", type=str, default="", nargs='?', help="URI of the input stream")
# # parser.add_argument("output_URI", type=str, default="", nargs='?', help="URI of the output stream")
# # parser.add_argument("--network", type=str, default="ssd-mobilenet-v2", help="pre-trained model to load (see below for options)")
# # parser.add_argument("--overlay", type=str, default="box,labels,conf", help="detection overlay flags (e.g. --overlay=box,labels,conf)\nvalid combinations are:  'box', 'labels', 'conf', 'none'")
# # parser.add_argument("--threshold", type=float, default=0.5, help="minimum detection threshold to use")

# # is_headless = ["--headless"] if sys.argv[0].find('console.py') != -1 else [""]
# # try:
# # 	args = parser.parse_known_args()[0]
# # except:
# # 	print("")
# # 	parser.print_help()
# # 	sys.exit(0)

# # create video sources & outputs
# # input = jetson.utils.videoSource(opt.input_URI, argv=sys.argv)
# # output = jetson.utils.videoOutput(opt.output_URI, argv=sys.argv+is_headless)

