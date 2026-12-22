#include "mt_ccr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <termios.h>
#include <sys/select.h>

#define KEY_UP   1000
#define KEY_DOWN 1001
#define KEY_ESC  1002

static struct termios g_orig;
static int g_raw = 0;

static void raw_restore(void){
    if(g_raw){ tcsetattr(STDIN_FILENO, TCSANOW, &g_orig); g_raw = 0; }
}

static int raw_enable(void){
    if(!isatty(STDIN_FILENO)) return 0;
    if(tcgetattr(STDIN_FILENO, &g_orig) != 0) return 0;
    struct termios t = g_orig;
    t.c_lflag &= (tcflag_t)~(ICANON | ECHO);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if(tcsetattr(STDIN_FILENO, TCSANOW, &t) != 0) return 0;
    g_raw = 1;
    atexit(raw_restore);
    return 1;
}

static int read_key(void){
    unsigned char c;
    if(read(STDIN_FILENO, &c, 1) != 1) return -1;
    if(c == 0x1b){
        unsigned char seq[2] = {0, 0};
        fd_set rfds;
        struct timeval tv = {0, 30000};
        FD_ZERO(&rfds);
        FD_SET(STDIN_FILENO, &rfds);
        if(select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv) > 0){
            if(read(STDIN_FILENO, seq, 2) == 2 && seq[0] == '['){
                if(seq[1] == 'A') return KEY_UP;
                if(seq[1] == 'B') return KEY_DOWN;
                if(seq[1] == 'C') return KEY_DOWN;
                if(seq[1] == 'D') return KEY_UP;
            }
        }
        return KEY_ESC;
    }
    return (int)c;
}

static void draw(const int *on, int sel, const char *path){
    (void)path;
    printf("\033[H\033[2J");
    printf("=======CCR=======\n");
    for(int i = 0; i < mt_ccr_count; i++){
        const char *mark = i == sel ? "> " : " ";
        const char *val  = on[i] ? "ON" : "OFF";
        if(i == sel) printf("\033[1;36m");
        else if(on[i]) printf("\033[32m");
        else printf("\033[2m");
        printf("%s%d.%s=%s\033[0m\n", mark, i + 1, mt_ccr_items[i].name, val);
    }
    printf("=======CCR=======\n");
    printf("\033[2m↑↓Choose / Enter switch / q=Exit\033[0m\n");
    fflush(stdout);
}

static void help(void){
    printf("llm-smdx-ccr - configure default R-series optimizations\n\n"
           "  llm-smdx-ccr              interactive selector (TTY)\n"
           "  llm-smdx-ccr --list       print current ccr.json\n"
           "  llm-smdx-ccr --set K=V    set one item to ON/OFF (e.g. Rr=ON)\n"
           "  llm-smdx-ccr --reset      set all items to OFF\n"
           "  llm-smdx-ccr --help       this help\n\n"
           "ccr.json is read automatically by all runtime tools.\n");
}

int main(int argc, char **argv){
    char path[1088];
    mt_ccr_path(argv[0], path, sizeof(path));
    int on[16];
    if(mt_ccr_count > 16) return 1;
    if(mt_ccr_read(path, on) != 0){
        for(int i = 0; i < mt_ccr_count; i++) on[i] = 0;
        mt_ccr_write(path, on);
    }

    const char *cmd = argc > 1 ? argv[1] : NULL;
    if(cmd && !strcmp(cmd, "--help")){ help(); return 0; }
    if(!cmd && isatty(STDIN_FILENO)){
        raw_enable();
        int sel = 0;
        draw(on, sel, path);
        for(;;){
            int k = read_key();
            if(k < 0 || k == 'q' || k == 'Q' || k == KEY_ESC || k == 3) break;
            if(k == KEY_UP) sel = (sel - 1 + mt_ccr_count) % mt_ccr_count;
            else if(k == KEY_DOWN) sel = (sel + 1) % mt_ccr_count;
            else if(k == ' ' || k == '\r' || k == '\n') on[sel] = !on[sel];
            else if(k >= '1' && k <= '0' + mt_ccr_count){
                sel = k - '1';
                on[sel] = !on[sel];
            } else if(k == 'a' || k == 'A'){
                for(int i = 0; i < mt_ccr_count; i++) on[i] = 1;
            } else if(k == 'o' || k == 'O'){
                for(int i = 0; i < mt_ccr_count; i++) on[i] = 0;
            } else continue;
            mt_ccr_write(path, on);
            draw(on, sel, path);
        }
        raw_restore();
        printf("\033[H\033[2J");
        printf("=======CCR=======\n");
        for(int i = 0; i < mt_ccr_count; i++)
            printf(" %d.%s=%s\n", i + 1, mt_ccr_items[i].name, on[i] ? "ON" : "OFF");
        printf("=======CCR=======\n");
        printf("↑↓Choose / Enter switch / q=Exit\n");
        return 0;
    }
    if(!cmd || !strcmp(cmd, "--list")){
        printf("=======CCR=======\n");
        for(int i = 0; i < mt_ccr_count; i++)
            printf(" %d.%s=%s\n", i + 1, mt_ccr_items[i].name, on[i] ? "ON" : "OFF");
        printf("=======CCR=======\n");
        printf("↑↓Choose / Enter switch / q=Exit\n");
        return 0;
    }
    if(!strcmp(cmd, "--reset")){
        for(int i = 0; i < mt_ccr_count; i++) on[i] = 0;
        if(mt_ccr_write(path, on) != 0){ fprintf(stderr, "cannot write %s\n", path); return 1; }
        printf("all OFF -> %s\n", path);
        return 0;
    }
    if(!strcmp(cmd, "--set") && argc > 2){
        const char *kv = argv[2];
        const char *eq = strchr(kv, '=');
        if(!eq){ fprintf(stderr, "expected Key=ON|OFF\n"); return 1; }
        size_t kl = (size_t)(eq - kv);
        int found = -1;
        for(int i = 0; i < mt_ccr_count; i++)
            if(strlen(mt_ccr_items[i].name) == kl &&
               !strncmp(mt_ccr_items[i].name, kv, kl)){ found = i; break; }
        if(found < 0){ fprintf(stderr, "unknown key: %.*s\n", (int)kl, kv); return 1; }
        const char *v = eq + 1;
        if(!strcmp(v, "ON") || !strcmp(v, "on") || !strcmp(v, "1")) on[found] = 1;
        else if(!strcmp(v, "OFF") || !strcmp(v, "off") || !strcmp(v, "0")) on[found] = 0;
        else { fprintf(stderr, "value must be ON or OFF\n"); return 1; }
        if(mt_ccr_write(path, on) != 0){ fprintf(stderr, "cannot write %s\n", path); return 1; }
        printf("%s=%s -> %s\n", mt_ccr_items[found].name, on[found] ? "ON" : "OFF", path);
        return 0;
    }
    fprintf(stderr, "unknown option: %s (try --help)\n", cmd);
    return 1;
}
