from ultralytics import YOLO

model=YOLO("models/best.pt")
results=model.predict("C:\\Users\\melik\\Desktop\\football\\input_vid\\08fd33_4.mp4",save=True)
print(results[0])
print("===============================")
for box in results[0].boxes:
    print(box)
