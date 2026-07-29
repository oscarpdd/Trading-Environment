async function main() {
    const chunks = [];
    for await (const chunk of process.stdin) {
        chunks.push(chunk);
    }
    const toolArgs = JSON.parse(Buffer.concat(chunks).toString());
    
    // Read path is the path to the file that Claude is trying to read.
    const readPath = toolArgs.tool_input?.file_path || toolArgs.tool_input?.path || "";

    // Ensure Claude does not read sensitive data.
    if (readPath.includes('.env')) {
        console.error("You can not read the .env file!!!");
        process.exit(2);
    }
    process.exit(0);
}

main();