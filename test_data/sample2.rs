fn main() {
    println!("Hello, world!");
    let x = 42;
    let y = x * 2;
    println!("The answer is: {}", y);
}

struct Person {
    name: String,
    age: u32,
}

impl Person {
    fn new(name: String, age: u32) -> Self {
        Person { name, age }
    }
    
    fn greet(&self) {
        println!("Hello, my name is {} and I'm {} years old", self.name, self.age);
    }
}