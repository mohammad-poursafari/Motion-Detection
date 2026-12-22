import cv2


def main():
    # Initialize the webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Webcam not found!")
        return

    print("Motion Detection started. Press 'q' to quit.")

    # Read the first frame and convert it to grayscale
    ret, first_frame = cap.read()
    if not ret:
        print("Error: Failed to read first frame.")
        return

    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert current frame to grayscale and blur it
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Compute the absolute difference between the current frame and the first frame
        delta_frame = cv2.absdiff(prev_gray, gray)

        # Apply a threshold to highlight the moving areas
        thresh = cv2.threshold(delta_frame, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Find contours of the moving areas
        contours, _ = cv2.findContours(
            thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            # Ignore small movements (noise)
            if cv2.contourArea(contour) < 500:
                continue

            # Draw a bounding box around the moving object
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show the results
        cv2.imshow("Motion Detection", frame)
        cv2.imshow("Threshold", thresh)

        # Update the previous frame
        prev_gray = gray

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()