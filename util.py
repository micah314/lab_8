"""
Util for processing the data.
Authors:
Date:
"""

import tensorflow as tf

def to_dataset(sequence, length, shuffle=False, seed=None, batch_size=32):
    """
    TODO: add a comment here explaining this function
    """
    ds = tf.data.Dataset.from_tensor_slices(sequence) # makes a tensor from our long list of integers
    ds = ds.window(length + 1, shift=1, drop_remainder=True) # creates a window
    ds = ds.flat_map(lambda window_ds: window_ds.batch(length + 1)) # actually makes that window usable?
    if shuffle: # shuffle if it is the training data, but not validation or test
        ds = ds.shuffle(10_000, seed=seed)
    ds = ds.batch(batch_size) # creates the correct size of each batch
    return ds.map(lambda window: (window[:, :-1], window[:, 1:])).prefetch(1) # creates a map of all the batches with the windows?
    
def read_file():

    # reads in the file
    file = open('/homes/smathieson/Public/cs360/shakespeare/input.txt', 'r')

    # reads it as a string and makes it lowercase
    data = file.read().lower()
    return data
    pass

def create_dicts(data):
    # find the set of all the characters in the data and make it a sorted list
    all_chars = sorted(set(data))

    # create mapping dictionaries
    encoding_dict = {} # key is character, value is number
    decoding_dict = {} # key is number, value is character
    for i in range(len(all_chars)):
        encoding_dict[all_chars[i]] = i
        decoding_dict[i] = all_chars[i]

    print("encoding dict: ", encoding_dict)
    print("decoding dict: ", decoding_dict)

    return encoding_dict, decoding_dict

def encode_data(data, encoding_dict):
    encoded_data = []
    for char in data:
        encoded_data.append(encoding_dict[char])
    
    print("encoded length: ", len(encoded_data))
    return encoded_data


def main():
    data = read_file()
    encoding_dict, decoding_dict = create_dicts(data)
    vocab_size = len(encoding_dict)
    print("vocab size: ", vocab_size)
    encoded_data = encode_data(data, encoding_dict)

    # divide data into 80% train, 10% val, 10% test
    data_length = len(encoded_data)
    train_data = encoded_data[0:int(data_length*0.8)]
    val_data = encoded_data[int(data_length*0.8) +1 : int(data_length*0.9)]
    test_data = encoded_data[int(data_length*0.9)+1 : int(len(encoded_data))]

    # call to_dataset to make the actual datasets
    train_dataset = to_dataset(train_data, 5, shuffle=True) # shuffle the training data
    val_dataset = to_dataset(val_data, 5)
    test_dataset = to_dataset(test_data, 5)


main()
