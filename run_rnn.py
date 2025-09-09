"""
Recurrent neural network for text generation.
Authors:
Date:
"""

import tensorflow as tf
import util

def main():

    #calling util functions to prepare data
    data = util.read_file()
    encoding_dict, decoding_dict = util.create_dicts(data)
    vocab_size = len(encoding_dict)
    encoded_data =util.encode_data(data, encoding_dict)

    text_vec_layer = tf.keras.layers.TextVectorization(split="character",  standardize="lower")

    # divide data into 80% train, 10% val, 10% test
    data_length = len(encoded_data)
    train_data = encoded_data[0:int(data_length*0.8)]
    val_data = encoded_data[int(data_length*0.8) +1 : int(data_length*0.9)]
    test_data = encoded_data[int(data_length*0.9)+1 : int(len(encoded_data))]

    # call to_dataset to make the actual datasets
    train_dataset = util.to_dataset(train_data, 5, shuffle=True) # shuffle the training data
    val_dataset = util.to_dataset(val_data, 5)
    test_dataset = util.to_dataset(test_data, 5)
    
    # I think sodtmax as the activation? double check later
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=16),
        tf.keras.layers.GRU(128, return_sequences=True),
        tf.keras.layers.Dense(units =vocab_size,  activation = tf.keras.activations.softmax)
    ])
    
    #not positive on the compile, gussing similar to last time, also medium sure on the 
    #model.fit part
    model.compile(optimizer= tf.keras.optimizers.Adam(), loss = tf.keras.losses.SparseCategoricalCrossentropy(), metrics= ['accuracy'] )
    model_ckpt = tf.keras.callbacks.ModelCheckpoint(
        "rnn_shakespeare", monitor="val_accuracy", save_best_only=True)
    
    train_history = model.fit(train_dataset, validation_data= val_dataset, epochs = 10 ,callbacks=[model_ckpt])
    
    #model.load_weights("rnn_shakespeare")
    model.test(test_dataset)

    shakespeare_model = tf.keras.Sequential([
    text_vec_layer,
    tf.keras.layers.Lambda(lambda X: X - 2), # no <PAD> or <UNK> tokens
    model
    ])
    
    print(extend_text("To be or not to be", shakespeare_model, text_vec_layer=text_vec_layer, temperature=0.01 ))


def next_char(text,shak_model, text_vec_layer, temperature=1):
 y_proba = shak_model.predict([text])[0, -1:]
 rescaled_logits = tf.math.log(y_proba) / temperature
 char_id = tf.random.categorical(rescaled_logits, num_samples=1)[0, 0]
 return text_vec_layer.get_vocabulary()[char_id + 2]

def extend_text(text, shak_model, text_vec_layer,n_chars=50,temperature=1):
 for _ in range(n_chars):
    text += next_char(text, shak_model, text_vec_layer,temperature)
 return text

if __name__ == "__main__":
    main()
