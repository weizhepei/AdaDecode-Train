import json
import matplotlib.pyplot as plt
from tqdm import tqdm
def plot_loss_curve(file_path):
    with open('./train_loss.jsonl', 'r') as file:
        data = [json.loads(line) for line in file]
    
    # print(f'sample data: {data[0]}')
    # print(f'sample data: {data[0]["loss_layer_8_head"]}')

    # Extract loss values from the data
    loss_heads = ['loss_layer_8_head', 'loss_layer_16_head', 'loss_layer_24_head']
    losses = []
    for loss_head in loss_heads:
        losses.append([item[loss_head] for item in tqdm(data)])
    epochs = [item['epoch'] for item in data]

    # Plot the loss curve
    plt.figure(figsize=(10, 6))
    for loss in losses:
        plt.plot(epochs, loss, marker='o', linestyle='-', label=loss_heads[losses.index(loss)])
    plt.legend()
    # set legent as [Layer-8 loss, Layer-16 loss, Layer-24 loss]
    plt.legend(['Layer-8 loss', 'Layer-16 loss', 'Layer-24 loss'])

    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    # plt.title('Loss Curve for Different Heads')
    plt.grid(True)
    print(f'Saving loss curve to ./loss_curve.png')
    plt.savefig('./loss_curve.png')
    print(f'loss curve saved to ./loss_curve.png')
    # plt.show()


if __name__ == "__main__":
    plot_loss_curve('./train_loss.jsonl')
        

