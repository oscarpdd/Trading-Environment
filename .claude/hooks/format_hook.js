import { execSync } from "child_process";

// Leer la entrada estándar (stdin) enviada por Claude Code
async function readInput() {
    const chunks = [];
    for await (const chunk of process.stdin) {
        chunks.push(chunk);
    }
    return JSON.parse(Buffer.concat(chunks).toString());
}

async function main() {
    const input = await readInput();
    const file = input.tool_response?.filePath || input.toolinput?.file_path;

    // Solo procesar archivos de Python (.py)
    if (!file || !/\.(py)$/.test(file)) {
        process.exit(0);
    }

    // 1. Formatear el código con Black
    try {
        // Ejecutamos Black de forma silenciosa para que auto-formatee el archivo
        execSync(`black "${file}"`, { stdio: "ignore" });
    } catch (error) {
        // Black puede fallar si el código Python tiene errores de sintaxis graves
        console.error(`Error de sintaxis detectado por Black al intentar formatear: ${file}`);
        process.exit(2);
    }

    // 2. Ejecutar el linter con Flake8
    try {
        // Ejecutamos Flake8. Si todo está correcto, no produce output y su exit code es 0
        execSync(`flake8 "${file}"`, { encoding: "utf-8", stdio: ["ignore", "pipe", "pipe"] });
    } catch (error) {
        // Si Flake8 encuentra problemas, termina con un exit code distinto de 0
        // error.stdout contiene la lista de violaciones (ej. línea 10: E501 line too long)
        console.error(`Flake8 encontró problemas en ${file}:\n`);
        console.error(error.stdout);
        process.exit(2); // Retornamos 2 para que Claude Code sepa que la validación falló
    }

    // Si pasamos ambas pruebas, el hook finaliza con éxito
    process.exit(0);
}

main();