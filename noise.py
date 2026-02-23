import cv2
import matplotlib.pyplot as plt

def compare_noise_reduction(image_path):
    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if original_img is None:
        print("Error: Could not load image. Check the file path.")
        return
    
    #this is gaussian blur, it is good for general blurring, removes high frequency noise
    gaussian_cleaned = cv2.GaussianBlur(original_img, (5, 5), 0) 
    
    #there is this conv matrix which is passed over the image pixels
    median_cleaned = cv2.medianBlur(original_img, 5)
    plt.figure(figsize=(15, 5))

    # Plot Original
    plt.subplot(1, 3, 1)
    plt.imshow(original_img, cmap='gray')
    plt.title('Original Noisy Document')
    plt.axis('off')

    # Plot Gaussian Result
    plt.subplot(1, 3, 2)
    plt.imshow(gaussian_cleaned, cmap='gray')
    plt.title('Gaussian Blur (Notice blurred text edges)')
    plt.axis('off')

    # Plot Median Result
    plt.subplot(1, 3, 3)
    plt.imshow(median_cleaned, cmap='gray')
    plt.title('Median Blur (Crisp text edges)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# Run the function (Replace with your actual image name)
compare_noise_reduction('noisy_doc.jpg')