import numpy as np
import matplotlib.pyplot as plt



def initialize_weights(input_dim, hidden_dim, output_dim, ):
    w1 = np.random.normal(0, 1, (input_dim, hidden_dim))
    w2 = np.random.normal(0, 1, (hidden_dim, output_dim))
    b1 = np.zeros(hidden_dim)
    b2 = np.zeros(output_dim)
    return {'w1': w1, 'w2': w2, 'b1': b1, 'b2': b2}

def sigmoid(x):
    return 1/(1 + np.exp(-x))


def softmax(z):
    max = np.max(z, axis = 1, keepdims= True)
    nz = z - max
    return np.exp(nz) / np.sum(np.exp(nz), axis = 1, keepdims = True)

def forward(x, w1, w2, b1, b2):
    z1 = x @ w1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ w2 + b2
    y_hat =  softmax(z2)
    return {'z1': z1, 'a1': a1, 'z2': z2, 'y_hat': y_hat}

def backward(x, one_hot, w1, w2, b1, b2, forward_pass):
    
    #need to calculate the derivative of the loss with respect to each of the weights in one epoch of deep learning
    act = forward_pass(x, w1, w2, b1, b2)
    batch_size = one_hot.shape[0]
    
    dz2 = act['y_hat'] - one_hot 
    dw2 = act['a1'].T @ dz2 / batch_size  #dL/Da * Da/Dz * dz/dW2
    db2 = np.sum(dz2, axis = 0) /batch_size #dL/Da * Da/Dz * dz/db2
    dX = dz2 @ w2.T #dL/Da * da/dz * dz/dX
    dz1 = dX * act['a1'] * (1 - act['a1'])
    dw1 = x.T @ dz1 / batch_size  #dX * dX/dZ * dZ/ dW1 
    db1 = np.sum(dz1, axis = 0) / batch_size   #dX * dX/dZ * dZ/ db1
    return{'dw2': dw2, 'dw1': dw1, 'db2': db2, 'db1': db1}

def backward_reg(x, one_hot, w1, w2, b1, b2, forward_pass, reg):
    
    #need to calculate the derivative of the loss with respect to each of the weights in one epoch of deep learning
    act = forward_pass(x, w1, w2, b1, b2)
    batch_size = one_hot.shape[0]
    
    dz2 = act['y_hat'] - one_hot 
    dw2 = act['a1'].T @ dz2 / batch_size  #dL/Da * Da/Dz * dz/dW2
    db2 = np.sum(dz2, axis = 0) /batch_size #dL/Da * Da/Dz * dz/db2
    dX = dz2 @ w2.T #dL/Da * da/dz * dz/dX
    dz1 = dX * act['a1'] * (1 - act['a1'])
    dw1 = x.T @ dz1 / batch_size  #dX * dX/dZ * dZ/ dW1 
    db1 = np.sum(dz1, axis = 0) / batch_size   #dX * dX/dZ * dZ/ db1
    return{'dw2': dw2 + reg * w2, 'dw1': dw1 + reg * w1, 'db2': db2, 'db1': db1}


def one_hot_labels(labels):
    one_hot_labels = np.zeros((labels.size, 10))
    one_hot_labels[np.arange(labels.size), labels.astype(int)] = 1
    return one_hot_labels

def read_data(images_file, labels_file):
    x = np.loadtxt(images_file, delimiter = ',')
    y = np.loadtxt(labels_file, delimiter = ',')
    return x, y

def grad_descent_epoch(weights, full_x, full_y, batch_size, lr):
    
    for i in range(full_y.size // batch_size):
        x = full_x[i * batch_size: (i + 1) * batch_size]
        y = full_y[i * batch_size: (i + 1) * batch_size]
        one_hot = one_hot_labels(y)
        derivatives = backward_reg(x, one_hot, weights['w1'], weights['w2'], weights['b1'], weights['b2'], forward, 0.001 )
        weights['w1'] = weights['w1'] - lr * derivatives['dw1']
        weights['w2'] = weights['w2'] - lr * derivatives['dw2']
        weights['b1'] = weights['b1'] - lr * derivatives['db1']
        weights['b2'] = weights['b2'] - lr * derivatives['db2']

def train(input_dim, hidden_dim, output_dim, train_x, train_y, dev_x, dev_y, batch_size, epochs, lr):

    weights = initialize_weights(input_dim, hidden_dim, output_dim)
    train_loss_list = []
    dev_loss_list = []
    train_accuracy_list = []
    dev_accuracy_list = []
    
    for epoch in range(epochs):
        p = np.random.permutation(train_y.size)
        train_x = train_x[p]
        train_y = train_y[p]
        grad_descent_epoch(weights, train_x, train_y, batch_size, lr)
        
        one_hot_all = one_hot_labels(train_y)
        train_fwd = forward(train_x, weights['w1'], weights['w2'], weights['b1'], weights['b2'])
        train_loss = -np.mean(np.sum(one_hot_all * np.log(train_fwd['y_hat'] + 1e-10), axis = 1))
        train_accuracy = get_accuracy(train_x, train_y, weights)
        
        one_hot_all = one_hot_labels(dev_y)
        dev_fwd = forward(dev_x, weights['w1'], weights['w2'], weights['b1'], weights['b2'])
        dev_loss = -np.mean(np.sum(one_hot_all * np.log(dev_fwd['y_hat'] + 1e-10), axis = 1))
        dev_accuracy = get_accuracy(dev_x, dev_y, weights)
        
        train_loss_list.append(train_loss)
        dev_loss_list.append(dev_loss)
        train_accuracy_list.append(train_accuracy)        
        dev_accuracy_list.append(dev_accuracy)

        print(f"Epoch: {epoch} Train Loss: {train_loss:.4f} Train Loss: {dev_loss:.4f}")        
    return weights, train_loss_list, dev_loss_list, train_accuracy_list, dev_accuracy_list

def get_accuracy(x, y, weights):
    result = forward(x, weights['w1'], weights['w2'], weights['b1'], weights['b2'])
    pred = np.argmax(result['y_hat'], axis = 1)
    return np.mean(pred == y)

def main():
    train_data, train_labels = read_data('./images_train.csv', './labels_train.csv')
    test_data, test_labels = read_data('./images_test.csv', './labels_test.csv')
    
    mean = np.mean(train_data)
    std = np.std(train_data)
    train_data = (train_data - mean) / std
    test_data = (test_data - mean) / std
    
    dev_data = train_data[0:10000]
    dev_labels = train_labels[0:10000]
    train_data = train_data[10000:]
    train_labels = train_labels[10000:]
    
    hidden_dim = 100
    output_dim = 10
    input_dim = train_data.shape[1]
    lr = 0.1
    batch_size = 100
    epochs = 30
    print(f"epochs: {epochs}")
    weights, train_loss, dev_loss, train_accuracy, dev_accuracy = train(input_dim, hidden_dim, output_dim, train_data, train_labels, dev_data, dev_labels, batch_size, epochs, lr)
    
    accuracy = get_accuracy(test_data, test_labels, weights)
    print(f"accuracy: {accuracy}")
    t = np.arange(epochs)
    
    fig, (ax1, ax2) = plt.subplots(2, 1)
    ax1.plot(t, train_loss,'r', label='train')
    ax1.plot(t, dev_loss, 'b', label='dev')
    ax1.set_xlabel('epochs')
    ax1.set_ylabel('loss')
    ax1.legend()
    
    ax2.plot(t, train_accuracy,'r', label='train')
    ax2.plot(t, dev_accuracy, 'b', label='dev')
    ax2.set_xlabel('epochs')
    ax2.set_ylabel('accuracy')
    ax2.legend()

    plt.show()


main()